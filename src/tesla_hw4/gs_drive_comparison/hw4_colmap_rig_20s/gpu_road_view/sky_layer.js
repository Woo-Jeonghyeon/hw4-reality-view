let drawObservedSky,drawSkySupport;

async function setupObservedSky(withSupport=false){
  await script("observed_sky.js");
  const atlas=window.observedSky;
  const packed=Uint8Array.from(atob(atlas.packed),c=>c.charCodeAt(0));
  const data=await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  if(data.byteLength!==atlas.width*atlas.height*atlas.count*4)throw Error("관측 하늘 지도 크기 불일치");
  const pass=program(`#version 300 es
    out vec2 ndc;
    void main(){
      ndc=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);
      gl_Position=vec4(ndc,0.,1.);
    }`,`#version 300 es
    precision highp float;
    uniform highp sampler2DArray skyMap;
    uniform mat3 axes;uniform vec2 resolution;uniform float focal,top,snapshot;
    in vec2 ndc;out vec4 color;
    void main(){
      vec3 ray=normalize(transpose(axes)*vec3(ndc*resolution/(2.*focal),1.));
      float elevation=asin(clamp(ray.z,-1.,1.));
      if(elevation<=0.||elevation>=top)discard;
      vec2 uv=vec2(atan(ray.y,ray.x)/6.28318530718+.5,elevation/top);
      color=texture(skyMap,vec3(uv,snapshot));
    }`);
  function atlasTexture(bytes){
  const tex=gl.createTexture();
  gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D_ARRAY,tex);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY,0,gl.RGBA8,atlas.width,atlas.height,atlas.count,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(bytes));
  for(const key of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D_ARRAY,key,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_WRAP_S,gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  return tex;
  }
  const measured=atlasTexture(data);
  let support;
  if(withSupport){
    await script("fixed_calibration/joint_fit/sky_support.js");
    const bytes=Uint8Array.from(atob(window.rigSkySupport),c=>c.charCodeAt(0));
    const raw=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    if(raw.byteLength!==data.byteLength)throw Error("하늘 보간 지도 크기 불일치");
    support=atlasTexture(raw);delete window.rigSkySupport;
  }
  gl.activeTexture(gl.TEXTURE0);gl.useProgram(pass.program);
  gl.uniform1i(gl.getUniformLocation(pass.program,"skyMap"),8);
  gl.uniform1f(gl.getUniformLocation(pass.program,"top"),atlas.top);
  const snapshot=gl.getUniformLocation(pass.program,"snapshot");
  const draw=(tex,camera,index)=>{
    gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D_ARRAY,tex);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(null);uniforms(pass,camera,index);
    gl.uniform1f(snapshot,Math.min(atlas.count-1,Math.floor(index/atlas.interval)));
    // Atlas RGB is premultiplied. Unobserved directions have zero alpha.
    gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES,0,3);
  };
  drawObservedSky=(camera,index)=>draw(measured,camera,index);
  if(support)drawSkySupport=(camera,index)=>draw(support,camera,index);
}
