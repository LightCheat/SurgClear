// CPU particle solver for a static height field. Units are mm, seconds, mm^3.
// Density is stored relative to rest density: m_j / rho_0 = volume_j.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Vec {
    double x{}, y{}, z{};
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec operator*(double k) const { return {x*k, y*k, z*k}; }
    void operator+=(Vec b) { *this = *this+b; }
    void operator-=(Vec b) { *this = *this-b; }
    double dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    double norm2() const { return dot(*this); }
};

Vec limited(Vec v, double limit) {
    const double s = v.norm2();
    return s > limit*limit ? v*(limit/std::sqrt(s)) : v;
}

struct Terrain {
    const double* bed;
    int side;
    double dx, half;

    // Height and the (unnormalized) upward normal of the bilinear patch.
    double sample(Vec p, Vec& n) const {
        const double u = std::clamp((p.x+half)/dx, 0., double(side-1));
        const double v = std::clamp((p.y+half)/dx, 0., double(side-1));
        int x = std::min(int(u), side-2), y = std::min(int(v), side-2);
        const double *a = bed + y*side+x;
        double s = u-x, t = v-y;
        const double lo = a[0]*(1-s)+a[1]*s, hi = a[side]*(1-s)+a[side+1]*s;
        n = {((a[0]-a[1])*(1-t)+(a[side]-a[side+1])*t)/dx, (lo-hi)/dx, 1.};
        return lo*(1-t)+hi*t;
    }

    void project(Vec& p, Vec previous) const {
        Vec n;
        for (int k=0; k<3; ++k) {
            p.x = std::clamp(p.x, -half, half);
            p.y = std::clamp(p.y, -half, half);
            double depth = sample(p, n)-p.z;
            if (depth <= 0.) return;
            // Resolve penetration along the contact normal. This also gives
            // tangential motion under gravity without prescribing a flow path.
            p += n * (depth/n.norm2());
        }
        p.x = std::clamp(p.x, -half, half);
        p.y = std::clamp(p.y, -half, half);
        double floor = sample(p, n);
        if (floor > p.z+.35) {
            p.x = previous.x;
            p.y = previous.y;
            floor = sample(p, n);
        }
        p.z = std::max(p.z, floor);
    }
};

constexpr double pi = 3.14159265358979323846;
constexpr double h = 2.25;   // kernel support in mm
constexpr double poly = 315./(64*pi*h*h*h);
constexpr double spiky = 45./(pi*h*h*h*h);
constexpr double lap = 45./(pi*h*h*h*h*h);
constexpr double sound = 850.;   // reduced sound speed for the WCSPH demo
constexpr double nu = 3.3;       // kinematic viscosity, mm^2/s

struct Pair {
    int i, j;
    Vec grad, unit;
    double weight, distance;
};
struct Cell { int x,y,z; };

class Solver {
    const int count;
    const Terrain surface;
    std::vector<int> first, next;
    std::vector<Cell> cells;
    std::vector<Pair> pairs;
    std::vector<Vec> gradient, delta, old;
    std::vector<double> lambda, denominator;
    int bucket(int x, int y, int z) const {
        return (uint32_t(x)*73856093u ^ uint32_t(y)*19349663u ^
                uint32_t(z)*83492791u) & (first.size()-1);
    }

    // Build a sparse cell list, visiting each unordered pair exactly once.
    void neighbors() {
        std::fill(first.begin(), first.end(), -1);
        pairs.clear();
        for (int i=0; i<count; ++i) {
            rho[i] = vol[i]*poly;
            const Vec p = pos[i];
            const Cell cell{int(std::floor(p.x/h)), int(std::floor(p.y/h)),
                            int(std::floor(p.z/h))};
            cells[i] = cell;
            for (int z=cell.z-1; z<=cell.z+1; ++z)
            for (int y=cell.y-1; y<=cell.y+1; ++y)
            for (int x=cell.x-1; x<=cell.x+1; ++x) {
                for (int j=first[bucket(x,y,z)]; j!=-1; j=next[j]) {
                    const Cell c = cells[j];
                    if (c.x!=x || c.y!=y || c.z!=z) continue;
                    Vec diff = p-pos[j];
                    double r2 = diff.norm2();
                    if (r2 >= h*h) continue;
                    double r = std::sqrt(r2), u = 1.-r/h, s = 1.-r2/(h*h);
                    double w = poly*s*s*s;
                    rho[i] += vol[j]*w;
                    rho[j] += vol[i]*w;
                    Vec unit = r > 1e-9 ? diff*(1./r) : Vec{1.,0.,0.};
                    pairs.push_back({i,j,unit*(-spiky*u*u),unit,w,r});
                }
            }
            int k = bucket(cell.x,cell.y,cell.z);
            next[i] = first[k];
            first[k] = i;
        }
    }

    // Macklin & Mueller, Position Based Fluids. Unilateral compression
    // constraints at free surfaces, with volume-weighted kernel gradients.
    void density_projection() {
        std::fill(gradient.begin(),gradient.end(),Vec{});
        std::fill(denominator.begin(),denominator.end(),0.);
        for (const Pair& p : pairs) {
            Vec gi = p.grad*vol[p.j], gj = p.grad*vol[p.i];
            gradient[p.i] += gi;
            gradient[p.j] -= gj;
            // Scale the multiplier by V_i so inverse masses still cancel
            // for unequal parcels (during the ramp and partial suction).
            double diagonal = vol[p.i]*vol[p.j]*p.grad.norm2();
            denominator[p.i] += diagonal;
            denominator[p.j] += diagonal;
        }
        for (int i=0; i<count; ++i) {
            lambda[i] = -std::max(0., rho[i]-1.) /
                        (gradient[i].norm2()+denominator[i]+.015);
            delta[i] = {};
        }
        for (const Pair& p : pairs) {
            int i = p.i, j = p.j;
            double q = p.weight / (poly*.91*.91*.91);
            double scorr = -.003*q*q*q*q;
            Vec corr = p.grad*(lambda[i]+lambda[j]+scorr);
            delta[i] += corr*vol[j];
            delta[j] -= corr*vol[i];
        }
        for (int i=0; i<count; ++i) {
            pos[i] += limited(delta[i]*.65, .18);
            surface.project(pos[i], old[i]);
        }
    }

    void pbf(double dt) {
        for (int i=0; i<count; ++i) {
            vel[i].z -= 9810*dt;
            pos[i] += vel[i]*dt;
            surface.project(pos[i], old[i]);
        }
        for (int iteration=0; iteration<4; ++iteration) {
            neighbors();
            density_projection();
        }
        // Reconstruct velocities from the corrected positions, then XSPH.
        for (int i=0; i<count; ++i) {
            vel[i] = (pos[i]-old[i])*(1./dt);
            delta[i] = {};
        }
        for (const Pair& p : pairs) {
            int i=p.i, j=p.j;
            Vec blend = (vel[j]-vel[i])*(.095*p.weight/std::max(.5, .5*(rho[i]+rho[j])));
            delta[i] += blend*vol[j];
            delta[j] -= blend*vol[i];
        }
        for (int i=0; i<count; ++i) vel[i] += delta[i];
    }

    // Weakly compressible SPH. Linear pressure equation of state with pressure
    // clamped at zero on the free surface. Equal and opposite pair forces.
    void sph(double dt) {
        neighbors();
        for (int i=0; i<count; ++i) {
            lambda[i] = sound*sound*std::max(0.,rho[i]-1.);
            delta[i] = {0.,0.,-9810.};
        }
        for (const Pair& p : pairs) {
            int i=p.i, j=p.j;
            double inv = 1./(std::max(.25,rho[i])*std::max(.25,rho[j]));
            Vec pressure = p.grad*(-.5*(lambda[i]+lambda[j])*inv);
            Vec visc = (vel[j]-vel[i])*(nu*lap*(1.-p.distance/h)*inv);
            // Short-range stabilization of isolated pairs near a dry boundary.
            Vec core = p.unit*(90000.*std::max(0., .83-p.distance));
            Vec acceleration = pressure+visc+core;
            delta[i] += acceleration*vol[j];
            delta[j] -= acceleration*vol[i];
        }
        for (int i=0; i<count; ++i) {
            vel[i] = limited(vel[i]+delta[i]*dt, 550.);
            pos[i] += vel[i]*dt;
            surface.project(pos[i], old[i]);
        }
    }

public:
    std::vector<Vec> pos, vel;
    std::vector<double> vol, rho;
    Solver(int n, Terrain t) : count(n), surface(t), next(n), cells(n),
        gradient(n), delta(n), old(n), lambda(n), denominator(n),
        pos(n), vel(n), vol(n), rho(n) {
        int capacity=64;
        while (capacity<8*n) capacity*=2;
        first.resize(capacity);
        pairs.reserve(n*12);
    }

    void run(bool use_sph, double duration) {
        const int steps = std::max(1, int(std::ceil(duration/(use_sph ? .0005 : .002)-1e-9)));
        const double dt=duration/steps;
        for (int k=0; k<steps; ++k) {
            old=pos;
            if (use_sph) sph(dt); else pbf(dt);
            for (int i=0; i<count; ++i) {
                Vec n;
                bool wet = pos[i].z <= surface.sample(pos[i],n)+.04;
                if (wet) {
                    vel[i] -= n*(std::min(0.,vel[i].dot(n))/n.norm2());
                }
                vel[i] = limited(vel[i],550.)*std::exp(-(wet ? 38. : 3.)*dt);
            }
        }
        neighbors();
    }
};
}  // namespace

extern "C" int fluid_step(int sph, int n, double dt, const double* bed, int side,
                          double dx, double* xyz, double* velocity,
                          const double* ml, double* density) noexcept {
    try {
        Solver solver(n, {bed,side,dx,.5*dx*(side-1)});
        for (int i=0; i<n; ++i) {
            solver.pos[i]={xyz[3*i],xyz[3*i+1],xyz[3*i+2]};
            solver.vel[i]={velocity[3*i],velocity[3*i+1],velocity[3*i+2]};
            solver.vol[i]=ml[i]*1000.;
        }
        solver.run(sph, dt);
        for (int i=0; i<n; ++i) {
            Vec p=solver.pos[i], v=solver.vel[i];
            if (!std::isfinite(p.norm2()+v.norm2()+solver.rho[i])) return 2;
            xyz[3*i]=p.x; xyz[3*i+1]=p.y; xyz[3*i+2]=p.z;
            velocity[3*i]=v.x; velocity[3*i+1]=v.y; velocity[3*i+2]=v.z;
            density[i]=solver.rho[i];
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
