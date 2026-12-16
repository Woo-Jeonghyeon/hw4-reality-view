let drawFrontBackground;

window.cameraBackgrounds={};
async function setupFrontBackground(distantOnly=false){
  const layers=[];
  for(const name of ['left_pillar','right_pillar','front'])layers.push(await loadCameraBackground(name,distantOnly));
  drawFrontBackground=(camera,index,sky)=>{
    if(sky)for(const draw of layers)draw(camera,index,true);
    for(const draw of layers)draw(camera,index,false);
  };
}
async function loadCameraBackground(name,distantOnly){
  await script("fixed_calibration/"+name+"_background.js");
  const a=window.cameraBackgrounds[name];
  const zipped=Uint8Array.from(atob(a.packed),c=>c.charCodeAt(0));
  const bytes=await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  if(bytes.byteLength!==a.width*a.height*a.count*4)throw Error("Front background texture length mismatch");
  const tex=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,tex);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY,0,gl.RGBA8,a.width,a.height,a.count,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(bytes));
  for(const param of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D_ARRAY,param,gl.NEAREST);
  const pass=program(`#version 300 es
    out vec2 screen;
    void main(){screen=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(screen,0.,1.);}`,
    `#version 300 es
    precision highp float;
    uniform highp sampler2DArray photos;
    uniform mat3 axes,sourceAxes;
    uniform vec3 eye,sourceEye;
    uniform vec2 resolution,sourceSize,center;
    uniform float focal,sourceFocal,snapshot;
    uniform float bins[9];
    uniform bool includeSky;
    in vec2 screen;out vec4 color;
    vec4 sampleView(vec3 p){
      vec2 uv=(center+sourceFocal*p.xy/p.z+.5)/sourceSize;
      if(any(lessThan(uv,vec2(0.)))||any(greaterThanEqual(uv,vec2(1.))))return vec4(0.);
      return texture(photos,vec3(uv,snapshot));
    }
    void main(){
      vec3 ray=sourceAxes*transpose(axes)*vec3(screen*resolution/(2.*focal),1.);
      if(ray.z<=.01)discard;
      vec3 offset=sourceAxes*(eye-sourceEye);
      if(includeSky){
        vec4 p=sampleView(ray);
        if(p.a<.999)discard;
        color=vec4(p.rgb,1.);return;
      }
      for(int i=${distantOnly?5:0};i<9;i++){
        float t=(bins[i]-offset.z)/ray.z;
        if(t<=.4)continue;
        vec4 p=sampleView(offset+ray*t);
        if(int(round(255.*p.a))==i+1){color=vec4(p.rgb,1.);return;}
      }
      discard;
    }`);
  const loc=name=>gl.getUniformLocation(pass.program,name);
  const srcEye=loc('sourceEye'),srcAxes=loc('sourceAxes'),snapshot=loc('snapshot'),includeSky=loc('includeSky');
  gl.useProgram(pass.program);gl.uniform1i(loc('photos'),0);
  gl.uniform1fv(loc('bins[0]'),a.bins);gl.uniform2fv(loc('sourceSize'),a.size);
  gl.uniform2fv(loc('center'),a.center);gl.uniform1f(loc('sourceFocal'),a.focal);
  return (camera,index,sky)=>{
    const seq=drivePlayback.sourceSeq[playbackIndex(index)];
    const k=Math.max(0,Math.min(a.count-1,Math.floor((seq-a.first)/a.step)));
    gl.bindVertexArray(null);uniforms(pass,camera,index);
    gl.uniform3fv(srcEye,a.poses[k][0]);gl.uniformMatrix3fv(srcAxes,false,a.poses[k][1]);
    gl.uniform1f(snapshot,k);gl.uniform1i(includeSky,sky);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,tex);gl.disable(gl.BLEND);
    gl.drawArrays(gl.TRIANGLES,0,3);
  };
}
