import bpy, sys, os, numpy as np, json, time, math
from pathlib import Path
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
from math import radians
b=bpy
out=Path(sys.argv[sys.argv.index('--')+1])
source=out/'shapes'
cfg=json.loads((out/'config.json').read_text(encoding='utf-8'))
plan=json.loads((out/'plan.json').read_text(encoding='utf-8'))
ratio=cfg['ratio']
sx=min(1.,ratio*0.75);sy=sx*4/(3*ratio)
detail=cfg['vessels']
start=time.time()
def log(*s):print(round(time.time()-start,2),*s,flush=True)
b.ops.wm.read_factory_settings(use_empty=True)
scene=b.context.scene
scene.name='腹腔镜视野  /  Local tissue study'
scene.unit_settings.system='METRIC'
scene.unit_settings.scale_length=cfg['width']/(12800*sx)
scene.unit_settings.length_unit='MILLIMETERS'
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.max_bounces=4
scene.cycles.diffuse_bounces=2
scene.cycles.glossy_bounces=2
scene.cycles.use_denoising=True
scene.cycles.samples=24
scene.cycles.adaptive_threshold=.045
scene.cycles.sample_clamp_indirect=3.0
scene.cycles.use_animated_seed=False
scene.render.resolution_x=1280
scene.render.resolution_y=960
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.render.filepath='//Endoscope.png'
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=-.27
scene.world=b.data.worlds.new('腔内散射光')
scene.world.use_nodes=True
bg=scene.world.node_tree.nodes.get('Background')
bg.inputs[0].default_value=(.43,.101,.067,1)
bg.inputs[1].default_value=.52
def coll(name,parent=None):
    c=b.data.collections.new(name)
    (parent if parent else scene.collection).children.link(c)
    return c
tissue=coll('01  组织结构   |   Tissue')
vessels=coll('02  表面血管   |   Vasculature')
rig=coll('03  腹腔镜及光源   |   Scope')
def linear(rgb):
    return tuple(((np.array(rgb)/255+.055)/1.055)**2.4)+(1,)
def simple(name,color,rough):
    mat=b.data.materials.new(name)
    mat.use_nodes=True
    p=mat.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value=linear(color)
    p.inputs['Roughness'].default_value=rough
    p.inputs['IOR'].default_value=1.329
    mat.diffuse_color=linear(color)
    return mat
mats={}
def skin(kind):
    if kind in mats:return mats[kind]
    name,col,r,s={'bowel':('肠袢浆膜',(213,130,118),.269,.22),'fat':('脂肪小叶',(217,111,46),.308,.19),'roof':('上缘皱襞',(206,104,76),.362,.17),'bed':('深部组织',(136,47,39),.39,.15),'fascia':('筋膜与系膜',(191,106,110),.24,.2),'fold':('浆膜褶皱',(201,115,108),.271,.21),'strand':('结缔纤维',(216,149,139),.221,.15)}[kind]
    mat=simple(name+'  /  '+kind,col,r)
    mats[kind]=mat
    nt=mat.node_tree
    p=nt.nodes['Principled BSDF'];p.location=(290,300)
    nt.nodes['Material Output'].location=(660,300)
    def node(t,x,y,label):
        n=nt.nodes.new('ShaderNode'+t)
        n.location=(x,y);n.label=label;return n
    def link(n,a,m,c):nt.links.new(n.outputs[a],m.inputs[c])
    rgb=node('VertexColor',-185,490,'分区色泽 / local pigmentation')
    rgb.layer_name='Tissue'
    link(rgb,'Color',p,'Base Color')
    p.inputs["Specular IOR Level"].default_value=.195
    p.inputs['Coat Weight'].default_value=.295 if kind!='bed' else .03
    p.inputs['Coat Roughness'].default_value=.116
    p.inputs['Coat IOR'].default_value=1.34
    p.inputs['Subsurface Weight'].default_value=s
    p.inputs['Subsurface Radius'].default_value=(1,.39,.2)
    p.inputs['Subsurface Scale'].default_value=.162 if kind!='bed' else .06
    coord=node('TexCoord',-1110,-10,'三维坐标 / object')
    def noise(x,y,scale,detail,label):
        a=node('TexNoise',x,y,label)
        a.inputs['Scale'].default_value=scale
        a.inputs['Detail'].default_value=detail
        a.inputs['Roughness'].default_value=.54
        a.inputs['Distortion'].default_value=.25
        link(coord,'Object',a,'Vector')
        return a
    no=noise(-840,290,5.6 if kind!='fat' else 7.2,3.2,'浅层起伏')
    micro=noise(-840,-150,28,2.6,'浆膜细纹')
    remap=node('MapRange',-272,225,'润湿度')
    remap.inputs['From Min'].default_value=.2
    remap.inputs['From Max'].default_value=.8
    remap.inputs['To Min'].default_value=r-.077
    remap.inputs['To Max'].default_value=r+.088
    link(no,'Fac',remap,'Value')
    link(remap,'Result',p,'Roughness')
    def bump(src,x,y,st,dist):
        n=node('Bump',x,y,'微表面')
        n.inputs['Strength'].default_value=st
        n.inputs['Distance'].default_value=dist
        link(src,'Fac',n,'Height')
        return n
    a=bump(micro,-541,-221,.225,.0055)
    bb=bump(no,-235,-118,.199,.014 if kind=='fat' else .009)
    link(a,'Normal',bb,'Normal')
    link(bb,'Normal',p,'Normal')
    link(bb,'Normal',p,'Coat Normal')
    return mat
venmat=[simple('细动脉  /  warm',(171,67,54),.296),simple('静脉  /  cool',(145,79,93),.30)]
for m in venmat:
    p=m.node_tree.nodes['Principled BSDF']
    p.inputs['Subsurface Weight'].default_value=.15
    p.inputs['Subsurface Scale'].default_value=.04
names=[part['name'] for part in plan['parts']]
D=16.8
def place(v):
    arr=np.c_[v[:,0]-640,480-v[:,1],v[:,2]]*.01
    arr[:,0]*=sx;arr[:,1]*=sy
    arr[:,2]=np.where(arr[:,2]<-1.78,-1.78+(arr[:,2]+1.78)*.55,arr[:,2])
    arr[:,:2]*=1-arr[:,2:3]/D
    return np.ascontiguousarray(arr,dtype='f')
def objmesh(name,v,f,col,mat):
    mesh=b.data.meshes.new(name)
    mesh.vertices.add(len(v));mesh.vertices.foreach_set('co',v.ravel())
    mesh.loops.add(f.size);mesh.loops.foreach_set('vertex_index',np.ascontiguousarray(f,dtype=np.int32).ravel())
    mesh.polygons.add(len(f));mesh.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype='i'))
    mesh.polygons.foreach_set('use_smooth',np.ones(len(f),dtype=bool))
    mesh.update(calc_edges=True)
    e=np.empty(len(mesh.loops),dtype='i')
    mesh.loops.foreach_get('edge_index',e)
    if not (np.bincount(e)==2).all():raise ValueError('Boundary in '+name)
    attr=mesh.color_attributes.new(name='Tissue',type='BYTE_COLOR',domain='POINT')
    rgba=np.ones((len(v),4),dtype='f')
    rgba[:,:3]=col
    attr.data.foreach_set('color_srgb',rgba.ravel())
    mesh.color_attributes.active_color=attr
    mesh.materials.append(mat)
    obj=b.data.objects.new(name,mesh);tissue.objects.link(obj)
    return obj
def lines(name,obj,paths):
    if not paths:return
    tree=BVHTree.FromObject(obj,b.context.evaluated_depsgraph_get())
    origin=Vector((0,0,D))
    data=b.data.curves.new(name,'CURVE')
    data.dimensions='3D'; data.resolution_u=2;data.bevel_depth=.01;data.bevel_resolution=2;data.use_fill_caps=True
    for m in venmat:data.materials.append(m)
    count=0
    for blue,opacity,pts in paths:
        branch=[]
        def flush():
            if len(branch)<4:return
            spline=data.splines.new('POLY')
            spline.points.add(len(branch)-1)
            a=np.array(branch,dtype='f')
            a[:,3]*=np.minimum(1,np.minimum(np.arange(len(a))+.18,np.arange(len(a),0,-1)-.72)*.46)
            spline.points.foreach_set('radius',a[:,3].copy())
            a[:,3]=1
            spline.points.foreach_set('co',a.ravel())
            spline.material_index=blue
        for x,y,r in pts:
            if x<-14 or x>1294 or y<-14 or y>974 or r<.18:
                flush();branch=[];continue
            direction=Vector((.01*sx*(x-640),.01*sy*(480-y),-D)).normalized()
            p,n,i,t=tree.ray_cast(origin,direction)
            if p is None or n.dot(-direction)<.27:
                flush();branch=[];continue
            radius=r*(.29+.25*opacity)
            p-=n*radius*.0078
            if branch and (p-Vector(branch[-1][:3])).length>.056:
                flush();branch=[]
            branch.append((*p,radius))
        flush()
    if len(data.splines):
        cv=b.data.objects.new(name,data);vessels.objects.link(cv)
        cv.parent=obj
        cv.visible_shadow=False
        cv.color=linear((148,48,48))
filled=(source/'support.npz').exists()
def populate():
    for path in sorted(source.glob('*.npz')):
        a=np.load(path)
        if path.stem=='support':
            name=f'{len(names)+1:02}  层间补形 · 可隐藏'
            mat=skin('bed').copy()
            mat.name='深层补形 / support'
            obj=objmesh(name,place(a['v']),a['f'],a['col'],mat)
            obj['操作']='隐藏本对象可查看原始层间空隙。补形与原组织局部交叠。'
            log('Loaded',name,len(obj.data.vertices))
            continue
        name=path.stem+'  '+names[int(path.stem)-1]
        obj=objmesh(name,place(a['v']),a['f'],a['col'],skin(str(a['kind'])))
        if detail:lines(path.stem+'  细血管 · '+names[int(path.stem)-1],obj,json.loads(path.with_suffix('.json').read_text()))
        log('Loaded',name,len(obj.data.vertices))
populate()
def aim(obj,loc,target):
    obj.location=loc
    from mathutils import Matrix
    z=(Vector(loc)-Vector(target)).normalized()
    x=Vector((0,1,0)).cross(z).normalized()
    y=z.cross(x)
    obj.rotation_euler=Matrix([x,y,z]).transposed().to_euler()
def camera(name,location,target,lens):
    data=b.data.cameras.new(name);data.sensor_fit='HORIZONTAL';data.lens=lens/sx
    data.clip_start=.025;data.clip_end=150;data.display_size=.68
    data.passepartout_alpha=1
    obj=b.data.objects.new(name,data);rig.objects.link(obj)
    aim(obj,location,target)
    return obj
cam=camera('01  主视角 · 中景',(0,0,D),(0,0,0),36*D/12.8)
cam2=camera('02  上缘 · 皱襞',(-1.18*sx,2.33*sy,15.84),(-.23*sx,.83*sy,.55),56.5)
cam3=camera('03  侧向 · 近景',(5.54*sx,-5.15*sy,12.5),(.95*sx,-.51*sy,.47),53)
scene.camera=cam
def lamp(name,xyz,energy,r,color):
    data=b.data.lights.new(name,'POINT')
    data.energy=energy;data.shadow_soft_size=r;data.color=color
    obj=b.data.objects.new(name,data);rig.objects.link(obj);obj.location=xyz
    return obj
key=lamp('镜头光 · 主',(-.88,-2.11,13.7),4370,.245,(1,.945,.925))
fill=lamp('镜头光 · 补',(.34,-1.77,12.8),2180,.158,(1,.93,.90))
bounce=lamp('漫射 · 暖光',(-.34,-2.5,7.6),565,3.6,(1,.58,.41))
def render(path,width,samples):
    scene.render.resolution_x=width;scene.render.resolution_y=round(width/ratio)
    scene.cycles.samples=samples
    scene.render.filepath=str(path)
    b.ops.render.render(write_still=True)
    log('Saved',path)
def setup():
    scene.frame_start=1;scene.frame_end=3
    for i,c in enumerate((cam,cam2,cam3),1):
        scene.timeline_markers.new(c.name,frame=i).camera=c
    scene.frame_set(1);scene.camera=cam
    scene.render.resolution_x=cfg['size'];scene.render.resolution_y=round(cfg['size']/ratio)
    scene.cycles.samples=40;scene.cycles.preview_samples=10
    scene.cycles.use_preview_denoising=True
    scene.cycles.adaptive_threshold=.035
    scene.render.filepath='//Endoscope_'
    scene['比例说明']=str(cfg['width'])+' mm / 主视参考宽度。尺寸及隐藏面为估计值。'
    scene['视角']='第1帧为主视角，第2帧观察上方皱襞，第3帧为前景侧向近景。'
    for obj in tissue.objects:
        origin=.5*(Vector(obj.bound_box[0])+Vector(obj.bound_box[6]))
        from mathutils import Matrix
        obj.data.transform(Matrix.Translation(-origin))
        obj.location=origin
        for child in obj.children:
            child.location=-origin
        obj['结构']='闭合外轮廓网格'
    b.context.view_layer.update()
    for scr in b.data.screens:
        for area in scr.areas:
            if area.type!='VIEW_3D':continue
            space=area.spaces.active
            space.clip_start=.015;space.clip_end=350
            space.overlay.show_overlays=False
            space.shading.type='SOLID'
            space.shading.color_type='VERTEX'
            space.shading.light='STUDIO';space.shading.studio_light='paint.sl'
            space.shading.show_specular_highlight=True
            space.shading.show_object_outline=False
            space.shading.show_cavity=True
            space.shading.cavity_type='BOTH'
            space.shading.curvature_ridge_factor=.33
            space.shading.curvature_valley_factor=.72
            space.shading.cavity_ridge_factor=.46
            space.shading.cavity_valley_factor=1.2
            space.shading.background_type='WORLD'
            space.region_3d.view_location=(0,0,.2)
            space.region_3d.view_distance=17.3
            space.region_3d.view_rotation=Quaternion((1,0,0,0))
            space.region_3d.view_perspective='PERSP'
            space.lens=49
            if scr.name=='Layout':
                space.camera=cam
                space.region_3d.view_camera_zoom=13
                space.region_3d.view_perspective='CAMERA'
            if scr.name=='Modeling':
                space.region_3d.view_rotation=Quaternion((0,0,1),radians(19))@Quaternion((1,0,0),radians(37))
                space.region_3d.view_distance=24
                space.shading.color_type='SINGLE'
                space.shading.single_color=(.77,.73,.65)
                space.shading.light='MATCAP'
                space.shading.studio_light='clay_studio.exr'
                space.shading.show_cavity=True
                space.shading.cavity_type='WORLD'
                space.shading.cavity_valley_factor=1.35
    scene.world.color=(.024,.018,.021)
    b.context.view_layer.objects.active=None
    scene.tool_settings.use_keyframe_insert_auto=False
    n=sum(len(o.data.polygons) for o in tissue.objects)
    nv=sum(len(o.data.vertices) for o in tissue.objects)
    nline=sum(len(o.data.splines) for o in vessels.objects)
    text=b.data.texts.new('说明 · READ ME')
    text.write(f"""TissueLab / 局部组织模型
{plan['summary']}
{len(tissue.objects)}个闭合网格，{nv:,}个顶点，{n:,}个面，{nline}条血管分支。
主视野宽度为{cfg['width']} mm。深度、背面与遮挡区为推断。隐藏层可能交叠。
时间轴第1、2、3帧切换正面、上缘、斜向相机。建模工作区查看白模。
使用顶点色和程序材质。曲线跟随对象变换，雕刻后请检查贴合度。
仅用于可视化，未标定物理参数。""")
    if filled:text.write('\n已生成可隐藏的层间补形。用于侧面外观，隐藏区与原网格有交叠。')
    info=dict(objects=len(tissue.objects),vertices=nv,faces=n,branches=nline,filled=filled)
    (out/'metrics.json').write_text(json.dumps(info))
    b.context.preferences.filepaths.save_version=0
    b.ops.wm.save_as_mainfile(filepath=str(out/cfg.get('filename','TissueLab.blend')),compress=True)

if cfg.get('trial'):
    render(out/'draft.png',640,5)
else:
    setup()
    render(out/'front.png',cfg['size'],cfg['samples'])
    scene.frame_set(3)
    render(out/'side.png',min(cfg['size'],1080),max(5,cfg['samples']//2))
    s=scene
    for m in list(s.timeline_markers):s.timeline_markers.remove(m)
    for o in list(s.objects):
        if o.type in ['LIGHT','CURVE']:o.hide_render=True
    s.render.resolution_percentage=100
    s.render.resolution_x=min(cfg['size'],1280);s.render.resolution_y=s.render.resolution_x*3//4
    c=s.camera
    c.data.type='ORTHO'
    c.location=(11,-16,21)
    c.rotation_euler=(Vector((0,0,-.5))-c.location).to_track_quat('-Z','Y').to_euler()
    b.context.view_layer.update()
    pts=[]
    for obj in s.objects:
        if obj.type!='MESH':continue
        a=np.empty(len(obj.data.vertices)*3,'f');obj.data.vertices.foreach_get('co',a)
        m=np.array(c.matrix_world.inverted()@obj.matrix_world)
        pts.append(a.reshape(-1,3)@m[:3,:3].T+m[:3,3])
    a=np.concatenate(pts)
    ext=np.ptp(a,axis=0)
    mid=(a.max(0)+a.min(0))*.5
    c.location+=c.rotation_euler.to_matrix()@Vector((mid[0],mid[1],0))
    c.data.ortho_scale=max(ext[0],ext[1]*4/3)*1.095
    def mat(n,color):
        mat=b.data.materials.new(n)
        mat.use_nodes=True
        p=mat.node_tree.nodes.get('Principled BSDF')
        p.inputs['Base Color'].default_value=(*color,1)
        p.inputs['Roughness'].default_value=.54
        p.inputs['IOR'].default_value=1.41
        return mat
    clay=mat('Biscuit',(.62,.586,.52))
    for o in s.objects:
        if o.type=='MESH':o.data.materials[0]=clay
    b.ops.mesh.primitive_plane_add(size=300,location=(0,0,-3.64))
    b.context.object.data.materials.append(mat('slate',(.044,.062,.092)))
    bg=s.world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.21,.25,.33,1);bg.inputs[1].default_value=.51
    def light(xyz,power,size,col):
        b.ops.object.light_add(type='AREA',location=xyz)
        l=b.context.object;l.rotation_euler=(Vector((0,0,0))-l.location).to_track_quat('-Z','Y').to_euler()
        l.data.shape='DISK';l.data.size=size;l.data.energy=power;l.data.color=col
    light((-8,2,11),2700,7,(1,.91,.8))
    light((10,-6,8),1200,8,(.67,.83,1))
    light((3,9,6),1900,6,(.82,.9,1))
    s.cycles.samples=min(cfg['samples'],14)
    s.cycles.adaptive_threshold=.055
    s.render.filepath=str(out/'clay.png')
    b.ops.render.render(write_still=True)
