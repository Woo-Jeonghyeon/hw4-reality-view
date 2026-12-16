// Shared 3D curves, fitted offline to original camera rays. Only a small
// subset of ground splats is shifted. The published scene stays read-only.
async function loadJointRoad() {
  const path='fixed_calibration/joint_fit/';
  await Promise.all(['joint_splat.js','joint_texture.js'].map(name=>script(path+name)));
  const {count,n,stride,packed}=window.jointSplat;
  const buf=Uint8Array.from(atob(packed),x=>x.charCodeAt(0));
  if (count!==route[359][3]||stride!==10||buf.byteLength!==stride*n)
    throw Error('공동 보정 파일이 현재 장면과 맞지 않음');
  const p=new DataView(buf.buffer), deltas=new Int16Array(count*3);
  let last=-1;
  for(let i=0;i<buf.length;i+=stride) {
    const id=p.getUint32(i,true);
    if(id<=last||id>=count)throw Error('공동 보정 인덱스 범위 오류');
    for(let j=0;j<3;j++){
      const mm=p.getInt16(i+4+2*j,true);
      if(Math.abs(mm)>(j===2?61:121))throw Error('공동 보정 이동량 범위 오류');
      if(!window.hw4PatchedFloor?.[id])deltas[3*id+j]=mm;
    }
    last=id;
  }
  gl.bindVertexArray(gsVAO);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER,deltas,gl.STATIC_DRAW);
  gl.enableVertexAttribArray(5);gl.vertexAttribPointer(5,3,gl.SHORT,false,0,0);
  gl.bindVertexArray(null);
  const info=window.jointTexture;
  const maps=await Promise.all(['image','stamp'].map(async key=>{
    const im=new Image();im.src='data:image/png;base64,'+info[key];await im.decode();
    if(im.width!==info.shape[0]||im.height!==info.shape[1])throw Error('공동 실선 사진 크기 오류');
    const tex=gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);const prev=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,tex);
    for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,param,gl.CLAMP_TO_EDGE);
    for(const param of [gl.TEXTURE_MAG_FILTER,gl.TEXTURE_MIN_FILTER])gl.texParameteri(gl.TEXTURE_2D,param,gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,im);
    gl.bindTexture(gl.TEXTURE_2D,prev);
    return tex;
  }));
  const pass=program(`#version 300 es
    void main(){
      vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      gl_Position=vec4(2.*p-1.,0.,1.);
    }`,`#version 300 es
    precision highp float;
    uniform vec3 eye;
    uniform mat3 axes;
    uniform vec4 layoutAxes;
    uniform vec2 resolution, origin, spacing;
    uniform float focal, panelX, maskScale;
    uniform highp sampler2D jointMap, jointData, foreground;
    out vec4 color;
    vec2 coord(vec2 pos){
      vec2 q=vec2(dot(pos,layoutAxes.xy),dot(pos,layoutAxes.zw));
      return ((q-origin)/spacing+.5)/vec2(textureSize(jointMap,0));
    }
    void main(){
      vec2 px=gl_FragCoord.xy-vec2(panelX,0.);
      vec3 ray=transpose(axes)*vec3((px-resolution*.5)/focal,1.);
      if(ray.z>=-.0001)discard;
      vec2 xy=eye.xy-ray.xy*eye.z/ray.z;
      vec2 uv=coord(xy);
      if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))discard;
      for(int i=0;i<2;i++){
        float z=(texture(jointData,uv).g*255.-128.)*.002;
        uv=coord(eye.xy+ray.xy*((z-eye.z)/ray.z));
      }
      // A ground texel can span less than a pixel in a grazing view.
      // Integrate coverage along the dominant cross-road screen differential
      // before compositing. Don't let an unresolved line replace a whole pixel.
      vec2 du=dFdx(uv),dv=dFdy(uv);
      vec2 major=abs(du.x)>abs(dv.x)?du:dv;
      float metres=length(vec2(du.x,dv.x))*spacing.x*float(textureSize(jointMap,0).x);
      float a=texture(jointData,uv).r;
      if(a<.004)discard;
      vec3 rgb=texture(jointMap,uv).rgb;
      if(metres>.065){
        vec4 filtered=vec4(0.);
        for(int i=-3;i<=3;i++){
          vec2 sampleUV=uv+major*(float(i)/7.);
          float weight=texture(jointData,sampleUV).r;
          filtered+=vec4(texture(jointMap,sampleUV).rgb*weight,weight);
        }
        rgb=filtered.rgb/max(.0001,filtered.a);
        a=filtered.a/7.*(1.-.85*smoothstep(.10,.32,metres));
      }
      float cover=texelFetch(foreground,ivec2(px*maskScale),0).a;
      color=vec4(rgb,a*(1.-cover));
    }`);
  const u=k=>gl.getUniformLocation(pass.program,k);
  gl.useProgram(pass.program);
  gl.uniform1i(u('jointMap'),0);gl.uniform1i(u('jointData'),1);gl.uniform1i(u('foreground'),3);
  gl.uniform4fv(u('layoutAxes'),info.axes);
  gl.uniform2fv(u('origin'),info.start);gl.uniform2fv(u('spacing'),info.step);
  const panel=u('panelX'), mask=u('maskScale');
  return (c,index,offset,scale)=>{
    gl.bindVertexArray(null);uniforms(pass,c,index);
    gl.uniform1f(panel,offset);gl.uniform1f(mask,scale);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,maps[0]);
    gl.activeTexture(gl.TEXTURE1);const prev=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,maps[1]);gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES,0,3);
    gl.bindTexture(gl.TEXTURE_2D,prev);gl.activeTexture(gl.TEXTURE0);
  };
}
