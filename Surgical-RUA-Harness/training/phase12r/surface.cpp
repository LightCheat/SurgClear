// Static world-space triangle BVH. All lengths in metres. No changes to MuJoCo.
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <vector>
using V=Eigen::Vector3d;
using M=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
using Map=Eigen::Map<const V>;
struct Box {
    V lo=V::Constant(1e9),hi=V::Constant(-1e9);
    void add(const V& v){lo=lo.cwiseMin(v);hi=hi.cwiseMax(v);}
    double gap(const Box& b) const {
        return (lo-b.hi).cwiseMax(b.lo-hi).maxCoeff(); // lower bound (L-infinity)
    }
};
struct Tri {V a,b,c;int tissue;};
struct Node {Box box;int begin,end,left=-1,right=-1;};
struct Tool {
    V p,z;double radius,half;
    // Signed distance and a supporting subgradient of a finite, flat-ended cylinder.
    // A negative half-length selects a ball.
    double sdf(const V& q,V& normal)const{
        V d=q-p;
        if(half<0){normal=d.normalized();return d.norm()-radius;}
        double h=z.dot(d);
        V lateral=d-h*z;
        double len=lateral.norm(),x=len-radius,y=std::abs(h)-half;
        V cap=h<0?-z:z;
        if(x<=0||y<=0){
            if(x>y) normal=lateral.normalized(); else normal=cap;
            return std::max(x,y);
        }
        double dist=std::sqrt(x*x+y*y);
        normal=(lateral*(x/len)+cap*y)/dist;
        return dist;
    }
    double lower(const Box& b) const {
        V n; V mid=(b.hi+b.lo)*.5;
        return sdf(mid,n)-n.cwiseAbs().dot((b.hi-b.lo)*.5);
    }
};
constexpr double tol=0.0000004;
struct Query {
    Tool t;
    double best;
    int id=-1;
    bool uncertain=false;
    // Point samples bound the minimum from above. Supporting planes of the convex
    // SDF bound the entire triangle from below, also for face/edge intersections.
    void refine(V a,V b,V c,int tissue,int depth){
        V n,q=(a+b+c)/3;
        double v=t.sdf(q,n);
        if(v<best){best=v;id=tissue;}
        double x=n.dot(a-q),y=n.dot(b-q),z=n.dot(c-q);
        if(v+std::min({x,y,z})>=best-tol)return;
        if(depth>58){uncertain=true;return;}
        double ab=(a-b).squaredNorm(),ac=(a-c).squaredNorm(),bc=(b-c).squaredNorm();
        if(bc>=ab&&bc>=ac){std::swap(a,c);std::swap(x,z);}
        else if(ac>=ab){std::swap(b,c);std::swap(y,z);}
        if(x>y)std::swap(a,b);
        V m=(a+b)*.5;
        refine(a,m,c,tissue,depth+1);
        refine(b,m,c,tissue,depth+1);
    }
};
struct Scene{
    std::vector<Tri> faces;
    std::vector<Node> nodes;
    int build(int i,int j){
        int k=nodes.size();nodes.push_back({});
        Node node;node.begin=i;node.end=j;
        for(int t=i;t<j;t++){
            const auto &p=faces[t];node.box.add(p.a);node.box.add(p.b);node.box.add(p.c);
        }
        if(j-i>8){
            int s; (node.box.hi-node.box.lo).maxCoeff(&s);
            int mid=(i+j)/2;
            std::nth_element(faces.begin()+i,faces.begin()+mid,faces.begin()+j,
                [s](const Tri& a,const Tri& b){return a.a[s]+a.b[s]+a.c[s]<b.a[s]+b.b[s]+b.c[s];});
            node.left=build(i,mid);node.right=build(mid,j);
        }
        nodes[k]=node;return k;
    }
    void walk(int k,Query& q)const{
        auto& n=nodes[k];
        if(q.t.lower(n.box)>=q.best)return;
        if(n.left<0){
            for(int i=n.begin;i<n.end;i++){
                auto& t=faces[i];q.refine(t.a,t.b,t.c,t.tissue,0);
            }
        }else{
            int i=n.left,j=n.right;
            if(q.t.lower(nodes[i].box)>q.t.lower(nodes[j].box))std::swap(i,j);
            walk(i,q);walk(j,q);
        }
    }
    // Conservative screen for non-tool links. An unresolved overlap fails closed.
    int boxhit(int k,const Box& box,double margin)const{
        auto& n=nodes[k];
        if(n.box.gap(box)>margin)return -1;
        if(n.left<0)return faces[n.begin].tissue;
        int id=boxhit(n.left,box,margin);return id>=0?id:boxhit(n.right,box,margin);
    }
    struct Part {int gid,type; V local,extent;double radius,half,bound; V prev;M rotation;double cache=-1;int tissue=-1;};
    std::vector<Part> parts;
    bool first=true;
    double best;
};
extern "C" {
Scene* create(){return new Scene;}
void discard(Scene* s){delete s;}
void triangles(Scene* s,int id,double* verts,int* faces,int n){
    for(int i=0;i<n;i++,faces+=3)s->faces.push_back({Map(verts+3*faces[0]),Map(verts+3*faces[1]),Map(verts+3*faces[2]),id});
}
void part(Scene* s,int id,int type,double* aabb,double r,double h,double bound){
    s->parts.push_back({id,type,Map(aabb),Map(aabb+3),r,h,bound,V::Zero(),M::Identity()});
}
void build(Scene* s){s->build(0,s->faces.size());}
void reset(Scene* s){s->first=true;s->best=.008;for(auto& p:s->parts)p.cache=-1;}
void query(Scene* s,double* pos,double* mat,double* out){
    // out = substep lower bound, swept bound, closest fresh upper, robot id, tissue id, unresolved, max motion
    out[0]=out[1]=out[2]=.008;out[3]=out[4]=-1;out[5]=out[6]=0;
    for(auto& a:s->parts){
        V now=Map(pos+3*a.gid);M rot=Eigen::Map<const M>(mat+9*a.gid);
        double motion=s->first?0:(now-a.prev).norm()+a.bound*(rot-a.rotation).norm()/std::sqrt(2.);
        if(!std::isfinite(motion)){out[5]=1;return;}
        out[6]=std::max(out[6],motion);
        a.prev=now;a.rotation=rot;
        if(a.type==0){
            V c=now+rot*a.local,extent=rot.cwiseAbs()*a.extent;
            Box box;box.add(c-extent);box.add(c+extent);
            int hit=s->boxhit(0,box,.008+motion);
            if(hit>=0){out[5]=1;out[3]=a.gid;out[4]=hit;return;}
            continue;
        }
        a.cache-=motion;
        if(a.cache<std::max(.00001+motion,s->best-tol)){
            Query q{{now,rot.col(2),a.radius,a.half},.008};
            s->walk(0,q);
            if(q.uncertain){out[5]=1;return;}
            a.cache=q.best-tol;a.tissue=q.id;
            if(q.best<out[2]){out[2]=q.best;out[3]=a.gid;out[4]=q.id;}
            s->best=std::min(s->best,q.best);
        }
        out[0]=std::min(out[0],a.cache);
        // Backward sweep covers linear translation and shortest-arc rotation.
        out[1]=std::min(out[1],a.cache-motion);
    }
    s->first=false;
}
}
