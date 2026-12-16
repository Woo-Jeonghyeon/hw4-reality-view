// Render the same three-camera ground surface as the middle-right review panel.
async function createObservedRoad(){
  const base='fixed_calibration/joint_fit/observed_surface/';
  window.observedRoadChunks=[];
  await script(base+'manifest.js');
  const data=window.observedRoadManifest;
  // History photos and current photos share the same floor transform. Preserve
  // the old matrices solely for the left pane of the photo comparison.
  await Promise.all([script('fixed_calibration/joint_fit/manual_road/projection.js'),
                     script('fixed_calibration/joint_fit/road_balance.js')]);
  const rig=window.hw4ManualProjection;
  const namesBySlot=['front','left_pillar','right_pillar'];
  const registered={
    transform:namesBySlot.map(name=>window.hw4FixedRoad.lookup[name]),
    models:[...namesBySlot,'right_pillar'].map(name=>{
      const c=rig.camera.find(cam=>cam.name===name);
      return {basis:c.rotation,eye:c.location,lens:c.fk};
    })
  };
  if(data.frames!==playFrames || data.first!==drivePlayback.sourceSeq[0] ||
     data.last!==drivePlayback.sourceSeq[playFrames-1])throw Error('사진 노면의 촬영 구간이 다릅니다.');
  const pass=program(`#version 300 es
    void main(){
      vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      gl_Position=vec4(p*2.-1.,0.,1.);
    }`,`#version 300 es
    precision highp float;
    precision highp int;
    uniform vec3 eye;
    uniform mat3 axes;
    uniform float focal,maskScale,panelX;
    uniform vec2 resolution;
    uniform highp sampler2DArray sourcePhotos;
    uniform highp isampler2D heightMap;
    uniform sampler2D foreground;
    uniform bool composite,selective;
    uniform highp sampler2D evidenceMap;
    uniform vec4 evidenceGrid;
    uniform vec2 evidenceOrigin;
    uniform float evidencePitch;
    uniform ivec4 grid,slots;
    uniform vec4 currentPose,donor[4],crosswalk;
    uniform mat3 reg[3],modelAxes[4];
    uniform vec3 physicalEye[3],modelEye[4],balance[3];
    uniform vec2 lens[4],areaOrigin,lateral,normal;
    uniform mat2 areaAxes;
    uniform int topRow;
    out vec4 color;
    vec2 localAt(vec2 world,vec4 pose){
      return mat2(pose.z,pose.w,-pose.w,pose.z)*(world-pose.xy);
    }
    float node(ivec2 q){
      if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,grid.zw)))return 0.;
      return float(texelFetch(heightMap,q,0).r)*.0001;
    }
    float elevation(vec2 world){
      vec2 p=world-vec2(grid.xy);
      ivec2 idx=ivec2(floor(p));
      vec2 t=round(fract(p)*32.)/32.;
      return mix(mix(node(idx),node(idx+ivec2(1,0)),t.x),
                 mix(node(idx+ivec2(0,1)),node(idx+ivec2(1,1)),t.x),t.y);
    }
    vec2 lensUV(int m,vec2 xy){
      vec3 q=modelAxes[m]*(vec3(xy,0.)-modelEye[m]);
      float disc=q.z*q.z+4.*lens[m].y*dot(q.xy,q.xy);
      return vec2(319.5,207.5)+q.xy*(2.*lens[m].x/max(.01,q.z+sqrt(max(.0001,disc))));
    }
    vec2 projection(int cam,vec2 xy,float z){
      vec3 c=physicalEye[cam];
      vec2 atFloor=c.xy+(xy-c.xy)*c.z/(c.z-z);
      vec3 p=reg[cam]*vec3(atFloor,1.);
      vec2 registered=p.xy/p.z;
      vec2 uv=lensUV(cam,registered);
      if(cam==2){
        vec2 area=areaAxes*(crosswalk.xy+mat2(crosswalk.z,-crosswalk.w,crosswalk.w,crosswalk.z)*registered)-areaOrigin;
        float a=dot(area,lateral),n=dot(area,normal);
        float w=clamp(min(min((a-2.5)/2.,(18.-a)/2.),min((n+7.)/1.7,(3.-n)/1.8)),0.,1.);
        uv=mix(uv,lensUV(3,registered),w*w*(3.-2.*w));
      }
      return uv;
    }
    bool isRoad(int cam,int slot,vec2 uv){
      ivec2 p=ivec2(roundEven(uv))+ivec2(cam*640,-topRow);
      return texelFetch(sourcePhotos,ivec3(p,slot),0).a>.998;
    }
    void main(){
      vec2 px=gl_FragCoord.xy-vec2(panelX,0.);
      vec3 ray=transpose(axes)*vec3((px-resolution*.5)/focal,1.);
      if(ray.z>=-.00001)discard;
      vec3 onPlane=eye-ray*(eye.z/ray.z);
      vec2 here=localAt(onPlane.xy,currentPose);
      if(here.y<=-9.||here.y>=46.||abs(here.x)>=19.)discard;
      float support=1.;
      if(selective){
        vec2 cell=(here-evidenceOrigin)/evidencePitch;
        if(any(lessThan(cell,vec2(.5))) || any(greaterThan(cell,evidenceGrid.zw-.5)))discard;
        support=texture(evidenceMap,(evidenceGrid.xy+cell)/vec2(textureSize(evidenceMap,0))).r;
        if(support<.004)discard;
      }
      vec3 target=onPlane;
      for(int n=0;n<3;n++)target=onPlane+ray*(elevation(target.xy)/ray.z);
      float best=0.;int cameraId=-1,donorId=0;vec2 uv=vec2(0.);
      for(int i=0;i<6;i++){
        int cam=max(0,i-3),j=i<4?i:0;
        vec2 xy=localAt(onPlane.xy,donor[j]);
        if(cam==0 && (xy.y<=2. || xy.y>=44. || abs(xy.x)>=.65*xy.y+3.))continue;
        if(cam!=0 && ((cam==1?-xy.x:xy.x)<=.2 || length(xy)>=29.))continue;
        vec2 q=projection(cam,xy,0.);
        float edge=min(min(q.x-3.,636.-q.x),min(q.y-202.,410.-q.y));
        float score=clamp(edge/24.,0.,1.)/(1.+dot(xy,xy)/196.)*(cam==0?1.6:1.);
        if(score<=best||!isRoad(cam,slots[j],q))continue;
        best=score;cameraId=cam;donorId=j;uv=q;
      }
      if(cameraId<0)discard;
      if(abs(target.z)>.002){
        vec2 q=projection(cameraId,localAt(target.xy,donor[donorId]),target.z);
        if(q.x>1.&&q.x<638.&&q.y>=float(topRow)&&q.y<414.&&isRoad(cameraId,slots[donorId],q))uv=q;
      }
      vec2 texel=vec2(cameraId*640,-topRow)+uv+.5;
      vec3 rgb=texture(sourcePhotos,vec3(texel/vec2(textureSize(sourcePhotos,0).xy),float(slots[donorId]))).rgb;
      float alpha=composite?1.-texelFetch(foreground,ivec2(px*maskScale),0).a:1.;
      rgb+=balance[cameraId]*(1.-smoothstep(.64,.85,dot(rgb,vec3(.299,.587,.114))));
      color=vec4(rgb,alpha*support);
    }`);
  const u=name=>gl.getUniformLocation(pass.program,name);
  gl.useProgram(pass.program);
  let selected;
  function setProjection(params){
    if(selected===params)return;
    selected=params;
    const offsets=params===registered?[0,2,1].flatMap(j=>window.hw4RoadBalance.delta[j].map(v=>v/255)):Array(9).fill(0);
    gl.uniform3fv(u('balance[0]'),offsets);
    for(const [name,values] of [['modelAxes',params.models.map(m=>m.basis)],['reg',params.transform]])
      gl.uniformMatrix3fv(u(name+'[0]'),false,values.flat());
    gl.uniform3fv(u('modelEye[0]'),params.models.flatMap(m=>m.eye));
    gl.uniform2fv(u('lens[0]'),params.models.flatMap(m=>m.lens));
  }
  gl.uniform3fv(u('physicalEye[0]'),data.eyes.flat());
  gl.uniformMatrix2fv(u('areaAxes'),false,data.area);
  for(const [name,value] of [['areaOrigin',data.origin],['lateral',data.lateral],['normal',data.normal]])gl.uniform2fv(u(name),value);
  gl.uniform1i(u('topRow'),data.top);gl.uniform1i(u('sourcePhotos'),0);
  gl.uniform1i(u('heightMap'),1);gl.uniform1i(u('foreground'),3);
  const names=['grid','slots','crosswalk','currentPose','donor[0]','panelX','maskScale','composite','selective','evidenceGrid'];
  const loc=Object.fromEntries(names.map(name=>[name,u(name)]));
  gl.uniform1i(u('evidenceMap'),6);
  const evidence=gl.createTexture();
  gl.activeTexture(gl.TEXTURE6);
  const prev6=gl.getParameter(gl.TEXTURE_BINDING_2D);
  gl.bindTexture(gl.TEXTURE_2D,evidence);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,1,1,0,gl.RED,gl.UNSIGNED_BYTE,new Uint8Array(1));
  for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.LINEAR);
  for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_2D,prev6);gl.activeTexture(gl.TEXTURE0);
  let evidenceInfo,evidenceReady;
  async function loadEvidence(){
    await script('fixed_calibration/joint_fit/lane_support.js');
    const a=window.laneEvidence;
    const im=new Image();im.src='data:image/png;base64,'+a.png;await im.decode();
    if(a.frames!==playFrames||a.first!==data.first||a.last!==data.last||
       im.width!==a.size[0]*a.columns||im.height!==a.size[1]*Math.ceil(playFrames/a.columns))
      throw Error('차선 관측과 재생 구간이 다릅니다.');
    gl.activeTexture(gl.TEXTURE6);
    const old=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,evidence);
    const conversion=gl.getParameter(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,gl.RED,gl.UNSIGNED_BYTE,im);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,conversion);
    gl.bindTexture(gl.TEXTURE_2D,old);gl.activeTexture(gl.TEXTURE0);
    gl.useProgram(pass.program);
    gl.uniform2fv(u('evidenceOrigin'),a.origin);gl.uniform1f(u('evidencePitch'),a.pitch);
    evidenceInfo=a;delete a.png;
  }
  const photos=gl.createTexture(),height=gl.createTexture(),cached=new Map();
  gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,photos);
  gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.RGBA8,3*640,416-data.top,8);
  for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D_ARRAY,p,gl.LINEAR);
  for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D_ARRAY,p,gl.CLAMP_TO_EDGE);
  let active=-1,slots,poses,row;
  function pose(p){return [p[0],p[1],Math.cos(p[2]),Math.sin(p[2])]}
  async function record(k){
    const id=Math.floor(k/data.chunk);
    await script(base+suffix(id));return observedRoadChunks[id][k%data.chunk];
  }
  async function prepare(k,selective=false){
    if(selective){evidenceReady??=loadEvidence();await evidenceReady}
    if(active===k)return;
    const ids=[0,9,21,36].map(lag=>Math.max(0,k-lag));
    const items=await Promise.all(ids.map(record));
    const missing=[...new Set(ids)].filter(i=>!cached.has(i));
    const decoded=await Promise.all(missing.map(async i=>{
      const im=new Image();im.src='data:image/webp;base64,'+items[ids.indexOf(i)].rgb;
      await im.decode();return im;
    }));
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,photos);
    missing.forEach((i,n)=>{
      if(cached.size===8){
        const old=[...cached.keys()].find(key=>!ids.includes(key));
        cached.delete(old);
      }
      const occupied=new Set(cached.values());let slot=0;while(occupied.has(slot))slot++;
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,slot,1920,416-data.top,1,gl.RGBA,gl.UNSIGNED_BYTE,decoded[n]);
      cached.set(i,slot);
    });
    row=items[0];slots=ids.map(i=>cached.get(i));poses=ids.flatMap(i=>pose(drivePlayback.sourcePoses[i]));
    const raw=Uint8Array.from(atob(row.z),c=>c.charCodeAt(0));
    gl.activeTexture(gl.TEXTURE1);const old=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,height);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.texImage2D(gl.TEXTURE_2D,0,gl.R16I,row.grid[2],row.grid[3],0,gl.RED_INTEGER,gl.SHORT,new Int16Array(raw.buffer));
    gl.bindTexture(gl.TEXTURE_2D,old);gl.activeTexture(gl.TEXTURE0);active=k;
  }
  function draw(c,index,offset,scale,withScene=true,selective=false){
    if(playbackIndex(index)!==active)throw Error('사진 노면과 재생 시점이 다릅니다.');
    gl.bindVertexArray(null);uniforms(pass,c,index);
    setProjection(typeof compareFixed==='function'&&compareFixed(mode)&&offset===0?data:registered);
    gl.uniform4iv(loc.grid,row.grid);gl.uniform4iv(loc.slots,slots);gl.uniform4fv(loc.crosswalk,row.cross);
    gl.uniform4fv(loc.currentPose,pose(drivePlayback.poses[active]));gl.uniform4fv(loc['donor[0]'],poses);
    gl.uniform1f(loc.panelX,offset);gl.uniform1f(loc.maskScale,scale);gl.uniform1i(loc.composite,withScene);
    gl.uniform1i(loc.selective,selective);
    if(selective){
      const {columns,size:[w,h]}=evidenceInfo;
      gl.uniform4f(loc.evidenceGrid,(active%columns)*w,Math.floor(active/columns)*h,w,h);
    }
    gl.activeTexture(gl.TEXTURE6);const old6=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,evidence);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D_ARRAY,photos);
    gl.activeTexture(gl.TEXTURE1);const old=gl.getParameter(gl.TEXTURE_BINDING_2D);gl.bindTexture(gl.TEXTURE_2D,height);
    gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.drawArrays(gl.TRIANGLES,0,3);
    gl.bindTexture(gl.TEXTURE_2D,old);
    gl.activeTexture(gl.TEXTURE6);gl.bindTexture(gl.TEXTURE_2D,old6);gl.activeTexture(gl.TEXTURE0);
  }
  return {draw,prepare};
}
