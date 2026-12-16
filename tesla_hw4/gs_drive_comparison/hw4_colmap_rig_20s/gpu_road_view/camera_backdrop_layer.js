window.cameraBackdropPages={};
window.cameraFarMasks={};
let loadCameraBackdrop;

// Decode and upload the next atlas while frames still use the current one.
// A seek can evict an unfinished request. Its texture is released on completion.
function texturePages(count,load){
  const entries=new Map();
  function fetchPage(page){
    if(entries.has(page))return entries.get(page);
    const pending=load(page).catch(error=>{
      if(entries.get(page)===pending)entries.delete(page);
      throw error;
    });
    entries.set(page,pending);
    return pending;
  }
  return async page=>{
    const result=await fetchPage(page);
    for(const [key,pending] of entries){
      if(key===page||key===page+1)continue;
      entries.delete(key);
      pending.then(textures=>textures.forEach(t=>gl.deleteTexture(t)),()=>{});
    }
    if(page+1<count)fetchPage(page+1).catch(()=>{});
    return result;
  };
}
async function pageTexture(type,data,wrapS=gl.CLAMP_TO_EDGE){
  const img=new Image();img.src="data:image/"+type+";base64,"+data;
  await img.decode();
  const tex=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,tex);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
  for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,wrapS);
  return tex;
}
async function setupCameraBackdrop(checkDistance=false){
  const folder="fixed_calibration/camera_backdrop/";
  await script(folder+"index.js");
  const a=window.cameraBackdrop;
  let page=-1,tex,mask;
  const getPage=texturePages(Math.ceil(playFrames/a.page),async next=>{
    await Promise.all([script(folder+next+".js"),checkDistance?script("fixed_calibration/surface_checked/far_"+next+".js"):null]);
    const textures=[await pageTexture("webp",cameraBackdropPages[next],gl.REPEAT)];
    if(checkDistance)textures.push(await pageTexture("png",cameraFarMasks[next],gl.REPEAT));
    return textures;
  });
  loadCameraBackdrop=async k=>{
    const next=Math.floor(k/a.page);if(page===next)return;
    [tex,mask]=await getPage(next);page=next;
  };
  const pass=program(`#version 300 es
    out vec2 screen;
    void main(){screen=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(screen,0.,1.);}`,
    `#version 300 es
    precision highp float;
    uniform sampler2D photos,farSupport;
    uniform mat3 axes;uniform vec3 eye,rig;
    uniform vec2 resolution,band;
    uniform float focal,radius,row,rows,height;
    uniform bool horizonOnly;
    in vec2 screen;out vec4 color;
    vec4 observed(vec2 uv){
      float sy=clamp(uv.y,.5/height,1.-.5/height);
      return texture(photos,vec2(fract(uv.x),(row+sy)/rows));
    }
    void main(){
      vec3 ray=transpose(axes)*vec3(screen*resolution/(2.*focal),1.);
      vec3 off=eye-vec3(rig.xy,1.6);
      float a=dot(ray.xy,ray.xy),b=dot(off.xy,ray.xy);
      float disc=b*b-a*(dot(off.xy,off.xy)-radius*radius);
      if(disc<=0. || a<.0001)discard;
      float t=(sqrt(disc)-b)/a;if(t<=0.)discard;
      vec3 p=off+t*ray;
      float support=1.;
      if(horizonOnly && p.z < -1.6 && ray.z < -.0001){
        float groundT=-eye.z/ray.z;
        if(groundT<=0.)discard;
        p=off+groundT*ray;
        support=smoothstep(12.,24.,length(p.xy));
      }
      float altitude=atan(p.z,length(p.xy));
      vec2 uv=vec2(fract((atan(p.x,p.y)-rig.z)/6.28318530718+.5),(altitude-band.x)/(band.y-band.x));
      if(uv.y<=0. || uv.y>=1.)discard;
      color=observed(uv);
      if(horizonOnly)color.a*=support*(1.-smoothstep(.09,.19,altitude));
      ${checkDistance?'color.a*=texture(farSupport,vec2(fract(uv.x),(row+clamp(uv.y,1./height,1.-1./height))/rows)).r;':''}
      color.a*=smoothstep(band.x,band.x+.045,altitude);
      if(color.a<.003)discard;
    }`);
  const loc=n=>gl.getUniformLocation(pass.program,n);
  const rig=loc('rig'),row=loc('row');
  gl.useProgram(pass.program);gl.uniform1i(loc('photos'),0);if(checkDistance)gl.uniform1i(loc('farSupport'),14);
  gl.uniform2f(loc('band'),a.low,a.high);gl.uniform1f(loc('radius'),a.radius);
  gl.uniform1f(loc('rows'),a.page);gl.uniform1f(loc('height'),a.height);
  const draw=(camera,index,horizonOnly)=>{
    const k=playbackIndex(index);if(page!==Math.floor(k/a.page))return;
    gl.bindVertexArray(null);uniforms(pass,camera,index);
    if(checkDistance){gl.activeTexture(gl.TEXTURE14);gl.bindTexture(gl.TEXTURE_2D,mask);}
    gl.uniform3fv(rig,poseAt(index).slice(0,3));gl.uniform1f(row,k%a.page);
    gl.uniform1i(loc('horizonOnly'),horizonOnly);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,tex);
    gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES,0,3);
  };
  drawFrontBackground=(camera,index)=>draw(camera,index,false);
  return (camera,index)=>draw(camera,index,true);
}

async function setupCheckedPhotoBackground(){
  await setupFrontBackground(true);
  const drawDistant=drawFrontBackground;
  await setupCameraBackdrop(true);
  const drawParallaxChecked=drawFrontBackground;
  drawFrontBackground=(camera,index,sky)=>{
    drawParallaxChecked(camera,index);
    drawDistant(camera,index,sky);
  };
}
