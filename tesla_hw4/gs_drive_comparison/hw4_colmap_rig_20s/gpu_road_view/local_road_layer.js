// Reproject recent pillar pixels onto the measured local road plane in world space.
async function setupLocalRoad(){
  await script('fixed_calibration/joint_fit/local_road_patches.js');
  const data=window.localRoadPatches;
  if(data.frames!==playFrames || data.first!==drivePlayback.sourceSeq[0] ||
     data.last!==drivePlayback.sourceSeq[playFrames-1])throw Error('국소 노면 촬영 구간이 다릅니다.');
  const image=new Image();
  image.src='data:image/png;base64,'+data.png;
  await image.decode();
  delete data.png;
  const texture=gl.createTexture();
  gl.activeTexture(gl.TEXTURE12);gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,image);
  for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.LINEAR);
  for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
  gl.activeTexture(gl.TEXTURE0);
  const pass=program(`#version 300 es
    uniform vec3 eye,sourceEye; uniform mat3 axes;
    uniform vec2 flatPoint,resolution; uniform float height,focal;
    out vec3 position;out vec2 localXY;
    void main(){
      vec3 centre=mix(vec3(flatPoint,0.),sourceEye,height/sourceEye.z);
      localXY=(2.*vec2(gl_VertexID&1,gl_VertexID>>1)-1.)*1.25;
      position=centre+vec3(localXY,0.);
      vec3 p=axes*(position-eye);
      gl_Position=vec4(2.*focal*p.xy/resolution,p.z-.8,p.z);
    }`,
    `#version 300 es
    precision highp float;
    uniform vec3 sourceEye;uniform mat3 sourceAxes;
    uniform vec2 lens,sourceCorner,atlasCorner;
    uniform float tileWidth,opacity,panelX,maskScale;
    uniform sampler2D sourcePhoto,foreground;
    in vec3 position;in vec2 localXY;out vec4 color;
    void main(){
      vec3 p=sourceAxes*(position-sourceEye);
      if(p.z<=.1)discard;
      float disc=p.z*p.z+4.*lens.y*dot(p.xy,p.xy);
      vec2 uv=vec2(319.5,207.5)+vec2(p.x,-p.y)*(2.*lens.x/max(.01,p.z+sqrt(max(.0001,disc))));
      vec2 tileUV=uv-sourceCorner;
      if(any(lessThan(tileUV,vec2(0.)))||any(greaterThan(tileUV,vec2(tileWidth-1.))))discard;
      vec4 observed=texture(sourcePhoto,(atlasCorner+tileUV+.5)/vec2(textureSize(sourcePhoto,0)));
      ivec2 maskPx=ivec2((gl_FragCoord.xy-vec2(panelX,0.))*maskScale);
      float clearRoad=1.-texelFetch(foreground,maskPx,0).a;
      float support=1.-smoothstep(1.,1.25,length(localXY));
      color=vec4(observed.rgb,observed.a*support*clearRoad*opacity);
    }`);
  const location=name=>gl.getUniformLocation(pass.program,name);
  const loc=Object.fromEntries(['height','sourceEye','sourceAxes','flatPoint','lens','sourceCorner',
                                'atlasCorner','opacity','panelX','maskScale'].map(n=>[n,location(n)]));
  gl.useProgram(pass.program);
  gl.uniform1i(location('sourcePhoto'),12);gl.uniform1i(location('foreground'),3);
  gl.uniform1f(location('tileWidth'),data.tile);
  const frames=Array.from({length:playFrames},()=>[]);
  for(const [i,row] of data.tracks.entries()){
    const [start,ci,x,y,u,v,height,w3,w6]=row;
    const cam=ci===1?'left_pillar':'right_pillar',model=window.sourceRig[cam];
    const [tx,ty,yaw]=drivePlayback.sourcePoses[start];
    const co=Math.cos(yaw),si=Math.sin(yaw);
    const rotate=([x,y,z])=>[co*x+si*y,-si*x+co*y,z];
    const eye=rotate(model.eye);eye[0]+=tx;eye[1]+=ty;
    const [r,up,f]=[model.r,model.u,model.f].map(rotate);
    const item={flat:[x,y],corner:[u,v],eye,axes:[r[0],up[0],f[0],r[1],up[1],f[1],r[2],up[2],f[2]],
                atlas:[(i%data.columns)*data.tile,Math.floor(i/data.columns)*data.tile],lens:data.lens[cam]};
    for(let age=1;age<=6 && start+age<frames.length;age++){
      const t=Math.max(0,(age-3)/3),z=height*(w3*(1-t)+w6*t);
      if(Math.abs(z)<=.002)continue;
      frames[start+age].push({item,z,opacity:(age===1 || age===6) ? 0.5 : 1});
    }
  }
  const count=k=>frames[k].length;
  function draw(c,index,offset,scale,heightScale=1){
    const patches=frames[playbackIndex(index)];
    if(!patches.length)return;
    gl.activeTexture(gl.TEXTURE12);gl.bindTexture(gl.TEXTURE_2D,texture);gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(null);uniforms(pass,c,index);
    gl.uniform1f(loc.panelX,offset);gl.uniform1f(loc.maskScale,scale);
    gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    for(const {item,z,opacity} of patches){
      gl.uniform3fv(loc.sourceEye,item.eye);gl.uniformMatrix3fv(loc.sourceAxes,false,item.axes);
      gl.uniform2fv(loc.flatPoint,item.flat);gl.uniform2fv(loc.lens,item.lens);
      gl.uniform2fv(loc.sourceCorner,item.corner);gl.uniform2fv(loc.atlasCorner,item.atlas);
      gl.uniform1f(loc.height,z*heightScale);gl.uniform1f(loc.opacity,opacity);
      gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    }
  }
  return {count,draw};
}
