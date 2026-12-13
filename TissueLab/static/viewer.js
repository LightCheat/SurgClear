// Compact WebGL2 viewer for decimated copies of the actual meshes.
export function viewer(canvas){
  const g=canvas.getContext('webgl2',{alpha:true,antialias:true});
  if(!g)throw Error('浏览器未启用WebGL2，请切换到白模预览。');
  const p=g.createProgram()
  function shader(kind,src){
    const s=g.createShader(kind);g.shaderSource(s,src);g.compileShader(s);
    if(!g.getShaderParameter(s,g.COMPILE_STATUS))throw Error('无法初始化3D预览。');
    g.attachShader(p,s)
  }
  shader(g.VERTEX_SHADER,`#version 300 es
  precision highp float;
  layout(location=0) in vec3 pos;
  layout(location=1) in vec3 norm;
  layout(location=2) in vec3 color;
  uniform vec4 view;
  out vec3 col;
  out vec3 n;
  void main(){
    float a=cos(view.x), b=sin(view.x), c=cos(view.y), d=sin(view.y);
    mat3 rot=mat3(a,d*b,-c*b, 0.,c,d, b,-a*d,c*a);
    vec3 v=rot*(pos+vec3(0.,0.,.07));
    gl_Position=vec4(v.xy*view.zw,-v.z*.4,1.);
    n=rot*norm;col=color;
  }`)
  shader(g.FRAGMENT_SHADER,`#version 300 es
  precision highp float;
  in vec3 col;in vec3 n;
  out vec4 pixel;
  void main(){
    vec3 N=normalize(n);
    vec3 L=normalize(vec3(-.6,.7,1.));
    float lit=.53+.48*max(0.,dot(N,L))+.11*max(0.,N.z);
    float wet=.18*pow(max(0.,dot(N,normalize(L+vec3(0,0,1)))),32.);
    pixel=vec4(col*lit+wet,1.);
  }`)
  g.linkProgram(p)
  if(!g.getProgramParameter(p,g.LINK_STATUS))throw Error('无法加载WebGL。')
  g.useProgram(p);g.enable(g.DEPTH_TEST)
  const param=g.getUniformLocation(p,'view')
  let yaw,pitch,zoom,drag,count=0,last=''
  const vbo=g.createBuffer(),ebo=g.createBuffer()
  g.bindBuffer(g.ARRAY_BUFFER,vbo);g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,ebo)
  for(let i=0;i<3;i++){g.enableVertexAttribArray(i);g.vertexAttribPointer(i,3,g.FLOAT,false,36,i*12)}
  function draw(){
    if(!canvas.clientWidth||!count)return
    const scale=Math.min(2,window.devicePixelRatio)
    const w=canvas.clientWidth*scale|0,h=canvas.clientHeight*scale|0
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    g.viewport(0,0,w,h);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT)
    const unit=Math.min(w*.83,h)
    g.uniform4f(param,yaw,pitch,zoom*unit/w,zoom*unit/h);g.drawElements(g.TRIANGLES,count,g.UNSIGNED_INT,0)
  }
  function reset(){yaw=-.32;pitch=.51;zoom=1;draw()}
  canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)}
  canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];draw()}
  canvas.onlostpointercapture=()=>drag=null
  canvas.ondblclick=reset
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.35,Math.min(5,zoom*Math.exp(-e.deltaY*.001)));draw()}
  new ResizeObserver(draw).observe(canvas)
  return async url=>{
    if(url!==last){
      const response=await fetch(url)
      if(!response.ok)throw Error('预览网格加载失败。')
      const data=await response.arrayBuffer(),n=new Uint32Array(data,0,1)[0]
      const indices=new Uint32Array(data,4+36*n)
      g.bufferData(g.ARRAY_BUFFER,new Float32Array(data,4,9*n),g.STATIC_DRAW)
      g.bufferData(g.ELEMENT_ARRAY_BUFFER,indices,g.STATIC_DRAW)
      count=indices.length;last=url
    }
    reset()
  }
}
