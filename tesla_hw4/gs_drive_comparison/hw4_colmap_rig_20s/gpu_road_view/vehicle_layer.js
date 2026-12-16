// The mesh shader uses the display-time rig. Sensor tracks store the
// relative pose in the exposure-time rig. Preserve the world position.
function hw4RegisterCapture(p,k,clock){
  const a=clock.sourcePoses[k],b=clock.poses[k],c=Math.cos(a[2]),s=Math.sin(a[2]);
  const dx=a[0]-b[0]+c*p[0]+s*p[1],dy=a[1]-b[1]-s*p[0]+c*p[1];
  const co=Math.cos(b[2]),si=Math.sin(b[2]),yaw=p[2]+a[2]-b[2];
  return [co*dx-si*dy,si*dx+co*dy,Math.atan2(Math.sin(yaw),Math.cos(yaw))];
}

let trafficLayer, trafficLoading;
const vehicleMode=new URLSearchParams(location.search).get("vehicles");
const liveVehicles=vehicleMode==="live";
const recordedVehicles=vehicleMode===null||vehicleMode==="recorded";
let recordedFrames, recordedImageTracks, recordedTrackHash, recordedRigHash;
let livePacket,livePending=false;
// A detector label is a new observation of the same body. It is not a
// measurement of a sudden change in wheelbase, width or roof height.
function stabilizeVehicleBodies(objects, tracks, index) {
  return objects.map(o=>{
    const b=o.body;
    if(!b)return o;
    let track=tracks.get(o.id);
    if(!track){
      track={initialClass:o.cls,shape:b.shape,target:b.size,size:b.size,roof:b.roof,
        candidate:null,count:0,last:index};
      tracks.set(o.id,track);
      return o;
    }
    if(o.predicted){
      // Coasting supplies no new dimensions or appearance evidence.
      return {...o,dims:track.size,body:{...b,shape:track.shape,size:track.size,roof:track.roof}};
    }
    if(b.shape && b.shape!==track.shape){
      track.count=track.candidate===b.shape && track.last===index-1 ? track.count+1 : 1;
      track.candidate=b.shape;
      if(track.count>=3){track.shape=b.shape;track.target=b.size;}
    }else{track.candidate=null;track.count=0;}
    track.last=index;
    // Only a confirmed shape can revise the size prior. Limit the change per
    // observation, including the first observation back after a camera gap.
    const step=(from,to)=>Math.max(from/1.01,Math.min(from*1.01,to));
    track.size=track.size.map((v,i)=>step(v,track.target[i]));
    if(!track.shape && o.cls===track.initialClass){
      track.roof=track.roof.map((v,i)=>step(v,b.roof[i]*track.size[2]/b.size[2]));
    }
    return {...o,dims:track.size,body:{...b,shape:track.shape,size:track.size,roof:track.roof}};
  });
}
const liveBodyTracks=new Map();
async function readExposure(index) {
  const response=await fetch("/step",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({index,start:index===0,session:livePacket?.session,
      estimator:index===0?el("estimator").value:undefined})});
  if(!response.ok)throw Error("순차 입력 실패 ("+response.status+")");
  const packet=await response.json();
  if(packet.index!==index||packet.seq!==drivePlayback.sourceSeq[index])throw Error("카메라 시점 불일치");
  if(packet.estimator!==el("estimator").value)throw Error("추정기 설정이 다릅니다. open_live_vehicles.cmd로 뷰어를 다시 열어 주세요.");
  if(index===0)liveBodyTracks.clear();
  packet.objects=stabilizeVehicleBodies(packet.objects,liveBodyTracks,index);
  livePacket=packet;
  frame=playbackTime(index);
  el("time").value=index;el("stamp").textContent=(index/playHz).toFixed(2)+"초";
  el("liveStats").textContent=packet.objects.length+"대 · 6개 입력 처리 "+packet.ms+" ms";
}
async function advanceLive() {
  if(livePending)return;
  livePending=true;
  try {
    let i=livePacket.index===playFrames-1?0:livePacket.index+1;
    while(playing && i<playFrames){
      await readExposure(i++);
      await update();while(drawing)await nextFrame();
    }
    if(i===playFrames)stop();
  }catch(e){fail(e)}finally{livePending=false}
}
function liveBody(tall) {
  const vertices=[];
  function face(quad,color){
    for(const j of [0,1,2,0,2,3])vertices.push(...quad[j],...color,-1,-1);
  }
  function shell(z0,z1,w0,w1,y0,y1,top0,top1,color){
    const ring=(w,a,b,z)=>[[-w,a,z],[w,a,z],[w,b,z],[-w,b,z]];
    const a=ring(w0,y0,y1,z0),b=ring(w1,top0,top1,z1);
    for(let i=0;i<4;i++){
      const j=(i+1)%4;face([a[i],a[j],b[j],b[i]],color.map(v=>v*(i%2?.86:.73)));
    }
    face(b,color);face(a,color);
  }
  shell(.08,.48,.48,.5,-.5,.5,-.5,.5,[.52,.59,.62]);
  if(tall){
    shell(.48,1,.5,.5,-.5,.24,-.5,.24,[.71,.76,.77]);
    shell(.48,.78,.46,.40,.26,.49,.26,.41,[.28,.39,.44]);
  }else shell(.48,.98,.48,.38,-.42,.35,-.28,.17,[.28,.39,.44]);
  return new Float32Array(vertices);
}
async function setupTrafficSwitch() {
  const box=el("vehicles");
  await script("ego_model3.js");
  if(liveVehicles){
    const estimator=el("estimator");
    const estimatorName=new URLSearchParams(location.search).get("estimator");
    estimator.value=["motion","weighted","dynamics"].includes(estimatorName)?estimatorName:"joint";
    el("estimatorControl").hidden=false;
    estimator.onchange=()=>{
      stop();
      const url=new URL(location.href);
      url.searchParams.set("estimator",estimator.value);
      location.assign(url);
    };
    box.checked=true;box.onchange=()=>update();box.parentElement.lastChild.textContent=" 주변 차량 표시";
    for(const id of ["time","seam","seven","nine","seventeen"])el(id).disabled=true;
    el("liveStats").hidden=false;
    await Promise.all([readExposure(0),script("vehicle_body.js")]);
    // Confirmation needs consecutive observations. Consume the next actual
    // exposure before showing the paused opening view.
    if(!livePacket.objects.length && playFrames>1)await readExposure(1);
    trafficLayer=makeTrafficLayer(null);
    return;
  }
  if(recordedVehicles){
    await Promise.all([script("recorded_vehicles.js"),script("vehicle_body.js")]);
    const bytes=Uint8Array.from(atob(window.recordedVehicleData),c=>c.charCodeAt(0));
    delete window.recordedVehicleData;
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const recording=await new Response(stream).json();
    if(recording.frames.length!==playFrames||recording.seq.length!==playFrames||
       recording.seq.some((s,k)=>s!==drivePlayback.sourceSeq[k]))throw Error("저장된 차량과 카메라 시점이 다릅니다.");
    recordedFrames=recording.frames;
    recordedTrackHash=recording.track_key;
    recordedRigHash=recording.rig_sha256;
    recordedImageTracks=recording.image_tracks;
    box.parentElement.lastChild.textContent=" 주변 차량 표시";
    box.checked=true;box.onchange=()=>update();
    el("liveStats").hidden=false;
    trafficLayer=makeTrafficLayer(null);
    return;
  }
  async function load() {
    await script("vehicle_tracks.js");
    const door=new Image();
    door.src="data:image/png;base64,"+vehicleTracks.door;
    await door.decode();
    trafficLayer=makeTrafficLayer(door);
  }
  box.checked=new URLSearchParams(location.search).get("vehicles")==="1";
  box.onchange=async()=>{
    try {
      if(box.checked)await (trafficLoading??=load());
      update();
    } catch(error) {trafficLoading=null;box.checked=false;fail(error)}
  };
  await (trafficLoading??=load());
}

function makeEgoShadow(wheelCenters){
  // One ground-plane quad, in the same metre coordinates as the ego mesh.
  const pass=program(`#version 300 es
    uniform mat3 axes;uniform vec3 eye,origin;uniform vec2 resolution,heading;
    uniform float focal;out vec2 local;
    void main(){
      vec2 corner=vec2(gl_VertexID & 1, gl_VertexID >> 1)*2.-1.;
      local=corner*vec2(2.4,3.8);
      mat2 rot=mat2(heading.y,-heading.x,heading.x,heading.y);
      vec3 p=axes*(origin+vec3(rot*local,0.)-eye);
      gl_Position=vec4(2.*focal*p.xy/resolution,p.z-.8,p.z);
    }`,`#version 300 es
    precision highp float;in vec2 local;uniform vec2 contacts[4];out vec4 color;
    float bodyDistance(vec2 pos){
      vec2 edge=abs(pos)-vec2(.55,1.91);
      return length(max(edge,0.))+min(max(edge.x,edge.y),0.)-.36;
    }
    void main(){
      float body=bodyDistance(local);
      float soft=.34*(1.-smoothstep(-.24,.85,bodyDistance(local-vec2(.08,.06))));
      float under=.26*(1.-smoothstep(-.18,.28,body));
      float contact=0.;
      for(int i=0;i<4;++i){
        vec2 d=(local-contacts[i])/vec2(.22,.32);
        contact=max(contact,.42*exp(-1.2*dot(d,d)));
      }
      float opacity=1.-(1.-soft)*(1.-under)*(1.-contact);
      if(opacity<.002)discard;
      color=vec4(0.,0.,0.,opacity);
    }`);
  const origin=gl.getUniformLocation(pass.program,"origin"), heading=gl.getUniformLocation(pass.program,"heading");
  gl.useProgram(pass.program);
  gl.uniform2fv(gl.getUniformLocation(pass.program,"contacts[0]"),wheelCenters);
  return (c,index,yaw)=>{
    if(c.eye[2]<=0)return;
    uniforms(pass,c,index);
    gl.uniform3fv(origin,world(-.42,0,0,index));
    gl.uniform2f(heading,Math.sin(yaw),Math.cos(yaw));
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ZERO,gl.ONE);
    gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    gl.disable(gl.BLEND);
  };
}

function makeEgoModel(){
  const pass=program(`#version 300 es
    layout(location=0)in vec3 pos;layout(location=1)in vec3 normal;layout(location=2)in vec3 rgb;
    layout(location=3)in float kind;layout(location=4)in vec4 wheel;
    uniform mat3 axes;uniform vec3 eye,origin;uniform vec2 resolution,heading;
    uniform float focal,station,steer;out vec3 n,v,tint;flat out int material;
    mat2 turn(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
    void main(){vec3 p=pos; n=normal;
      if(wheel.w>0.){p-=wheel.xyz;mat2 spin=turn(-station/wheel.z);p.yz=spin*p.yz;n.yz=spin*n.yz;
        if(wheel.w>1.){mat2 yaw=turn(-steer);p.xy=yaw*p.xy;n.xy=yaw*n.xy;}p+=wheel.xyz;}
      mat2 rot=mat2(heading.y,-heading.x,heading.x,heading.y);
      v=vec3(transpose(rot)*(eye-origin).xy,eye.z-origin.z)-p;
      vec3 q=axes*(origin+vec3(rot*p.xy,p.z)-eye);gl_Position=vec4(2.*focal*q.xy/resolution,q.z-.8,q.z);
      tint=rgb;material=int(kind+.5);}`,
    `#version 300 es
    precision highp float;in vec3 n,v,tint;flat in int material;out vec4 result;
    void main(){vec3 N=normalize(n),V=normalize(v),R=reflect(-V,N),L=normalize(vec3(-.45,-.5,1.));
      vec3 col=tint*(.40+.48*max(dot(N,L),0.)+.17*max(N.z,0.));
      float f=pow(1.-clamp(dot(N,V),0.,1.),3.);
      vec3 env=mix(vec3(.10,.13,.13),vec3(.74,.80,.82),smoothstep(-.13,.24,R.z));
      if(material==1)col=mix(col,env,.23+.40*f)+.14*pow(max(dot(R,L),0.),22.);
      if(material==2)col=tint*.62+env*(.30+.42*f);
      if(material==3)col+=tint*.25;
      result=vec4(col,1.);}`);
  const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const vao=gl.createVertexArray();gl.bindVertexArray(vao);
  const vertices=new Float32Array(decode(egoModel3.vertices).buffer);
  const contacts=new Map();
  for(let i=0;i<vertices.length;i+=14){
    if(vertices[i+13]>0){
      const x=vertices[i+10],y=vertices[i+11];
      contacts.set(x+","+y,[x,y]);
    }
  }
  if(contacts.size!==4)throw Error("자차 바퀴 접지점 수가 다릅니다.");
  const shadow=makeEgoShadow([...contacts.values()].flat());
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
  for(const [i,width,start] of [[0,3,0],[1,3,3],[2,3,6],[3,1,9],[4,4,10]]){
    gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,width,gl.FLOAT,false,56,start*4);
  }
  const indices=decode(egoModel3.indices);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  const station=[0],steer=[0],poses=drivePlayback.poses;
  for(let i=1;i<poses.length;i++){
    const a=poses[i-1],b=poses[i],ds=Math.hypot(b[0]-a[0],b[1]-a[1]);
    station.push(station[i-1]+ds);
    const dyaw=Math.atan2(Math.sin(b[2]-a[2]),Math.cos(b[2]-a[2]));
    steer.push(ds>.025?Math.max(-.65,Math.min(.65,Math.atan(2.875*dyaw/ds))):steer[i-1]);
  }
  const u=Object.fromEntries(["origin","heading","station","steer"].map(k=>[k,gl.getUniformLocation(pass.program,k)]));
  return {shadow,draw(c,index,k,yaw){
    uniforms(pass,c,index);gl.uniform3fv(u.origin,world(-.42,0,0,index));
    gl.uniform2f(u.heading,Math.sin(yaw),Math.cos(yaw));
    gl.uniform1f(u.station,station[k]);gl.uniform1f(u.steer,steer[k]);
    gl.bindVertexArray(vao);gl.drawElements(gl.TRIANGLES,indices.byteLength/4,gl.UNSIGNED_INT,0);
  }};
}
function makeTrafficShadows(){
  const pass=program(`#version 300 es
    uniform mat3 axes;uniform vec3 eye,origin;uniform vec2 resolution,heading,footprint;
    uniform float focal;out vec2 ground;
    void main(){
      ground=(vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.)*vec2(.79,.62);
      mat2 basis=mat2(heading.y,-heading.x,heading.x,heading.y);
      vec3 p=axes*(origin+vec3(basis*(ground*footprint),.012)-eye);
      gl_Position=vec4(2.*focal*p.xy/resolution,p.z-.8,p.z);
    }`,`#version 300 es
    precision highp float;in vec2 ground;out vec4 color;
    void main(){
      vec2 d=(abs(ground)-vec2(.35,.388))*vec2(1.,2.25);
      float r=length(max(d,0.))+min(max(d.x,d.y),0.);
      float shade=.23*(1.-smoothstep(-.05,.355,r))+.34*(1.-smoothstep(-.025,.171,r));
      if(shade<.002)discard;
      color=vec4(.006,.012,.016,shade);
    }`);
  const u=Object.fromEntries(['origin','heading','footprint'].map(n=>[n,gl.getUniformLocation(pass.program,n)]));
  return (c,index,instances,yaw)=>{
    if(!instances.length||c.eye[2]<=0)return;
    uniforms(pass,c,index);gl.bindVertexArray(null);
    gl.disable(gl.DEPTH_TEST);gl.disable(gl.STENCIL_TEST);gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ZERO,gl.ONE);
    for(const [,p,,o] of instances){
      if(!o?.body)continue;
      gl.uniform3fv(u.origin,world(p[0],p[1],0,index));
      gl.uniform2f(u.heading,Math.sin(yaw+p[2]),Math.cos(yaw+p[2]));
      gl.uniform2f(u.footprint,o.body.size[0],o.body.size[1]);
      gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    }
    gl.disable(gl.BLEND);gl.enable(gl.DEPTH_TEST);gl.enable(gl.STENCIL_TEST);
  };
}

// The original cargo geometry has side discs only. Add tread around the
// same hubs for both material modes. Static GPU mesh, built once.
function cargoTreads(){
  const vertices=[];
  function face(a,b,c,d,color){
    for(const point of [a,b,c,a,c,d])vertices.push(...point,...color,6,0);
  }
  for(const side of [-1,1])for(const axle of [-2.42,2.60]){
    const at=(half,r,t)=>[side*half/2.48,(axle+r*Math.cos(t))/7.4,(.43+r*Math.sin(t))/3.2];
    for(let i=0;i<28;i++){
      const a=i*Math.PI/14,b=(i+1)*Math.PI/14;
      face(at(.97,.43,a),at(1.23,.43,a),at(1.23,.43,b),at(.97,.43,b),[.065,.075,.082]);
      for(const [r1,r2,col] of [[.43,.25,[.09,.1,.11]],[.25,.20,[.47,.5,.51]],[.20,.11,[.18,.21,.22]],[.11,0,[.54,.56,.57]]]){
        face(at(1.23,r1,a),at(1.23,r2,a),at(1.23,r2,b),at(1.23,r1,b),col);
      }
    }
  }
  return new Float32Array(vertices);
}

function makeTrafficLayer(door) {
  const egoCar=makeEgoModel();
  const mesh=program(`#version 300 es
    layout(location=0)in vec3 pos;layout(location=1)in vec3 tint;layout(location=2)in vec2 uv;
    uniform vec3 origin,eye,scale;uniform mat3 axes;uniform vec2 heading,resolution;uniform float focal;
    out vec3 rgb;out vec2 tc;
    void main(){vec2 xy=mat2(heading.y,-heading.x,heading.x,heading.y)*(pos.xy*scale.xy);
      vec3 q=axes*(origin+vec3(xy,pos.z*scale.z)-eye);
      gl_Position=vec4(2.*focal*q.xy/resolution,q.z-.8,q.z);rgb=tint;tc=uv;}`,
    `#version 300 es
    precision highp float;in vec3 rgb;in vec2 tc;uniform sampler2D doorMap;out vec4 color;
    void main(){color=vec4(tc.x<0.?rgb:texture(doorMap,tc).rgb,1.);}`);
  const meshes={};
  const automatic=liveVehicles||recordedVehicles;
  const sources=automatic?{light:liveBody(false),heavy:liveBody(true),cargoTreads:cargoTreads(),...observedVehicleMeshes}:vehicleTracks.meshes;
  for(const [name,source] of Object.entries(sources)){
    const data=typeof source==="string"?Uint8Array.from(atob(source),c=>c.charCodeAt(0)):source;
    const vao=gl.createVertexArray();
    gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
    for(const [i,size,offset] of [[0,3,0],[1,3,12],[2,2,24]]){
      gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,size,gl.FLOAT,false,32,offset);
    }
    meshes[name]={vao,count:data.byteLength/32,vertices:name==='pickup'||name==='cargo'?
        new Float32Array(data.buffer,data.byteOffset,data.byteLength/4):null};
  }
  const foreground=program(sceneVertex.replace("0.,p.z);","p.z-.8,p.z);"),frag);
  foreground.preview=gl.getUniformLocation(foreground.program,"preview");
  foreground.keep=gl.getUniformLocation(foreground.program,"keep");
  const origin=gl.getUniformLocation(mesh.program,"origin"),heading=gl.getUniformLocation(mesh.program,"heading");
  const scale=gl.getUniformLocation(mesh.program,"scale");
  const observed=automatic?observedBodyRenderer(meshes):null;
  const contactShadows=automatic?makeTrafficShadows():null;
  const tex=gl.createTexture();gl.activeTexture(gl.TEXTURE6);gl.bindTexture(gl.TEXTURE_2D,tex);
  if(door)gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,door);
  else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.useProgram(mesh.program);gl.uniform1i(gl.getUniformLocation(mesh.program,"doorMap"),6);
  gl.activeTexture(gl.TEXTURE0);gl.bindVertexArray(null);
  return {draw(c,index,offset,replay,showEgo=true){
    if(!showEgo && !el("vehicles").checked)return;
    const k=playbackIndex(index),egoYaw=poseAt(index)[2];
    gl.enable(gl.SCISSOR_TEST);gl.scissor(offset,0,W,H);
    gl.stencilMask(255);gl.depthMask(true);gl.clearDepth(1);
    gl.clear(gl.DEPTH_BUFFER_BIT|gl.STENCIL_BUFFER_BIT);
    if(showEgo && el("egoShadow").checked){
      gl.disable(gl.DEPTH_TEST);gl.disable(gl.STENCIL_TEST);
      egoCar.shadow(c,index,egoYaw);
    }
    gl.enable(gl.STENCIL_TEST);gl.stencilFunc(gl.ALWAYS,1,255);gl.stencilOp(gl.KEEP,gl.KEEP,gl.REPLACE);
    gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.disable(gl.BLEND);
    uniforms(mesh,c,index);
    let objects=recordedVehicles?(replay??recordedFrames[k]):(livePacket?.index===k?livePacket.objects:[]);
    if(liveVehicles&&typeof hasSourceCamera==="function"&&hasSourceCamera())objects=objects.map(o=>o.capturePose?{...o,pose:o.relativeVelocity?hw4RegisterCapture(o.capturePose,k,drivePlayback):o.capturePose}:o);
    if(recordedVehicles)el("liveStats").textContent="저장된 자동 추적 · 6개 카메라 · "+objects.length+"대";
    const instances=!el("vehicles").checked?[]:automatic?objects.map(o=>
      [o.cls===7||o.cls===5?"heavy":"light",o.pose,o.dims,o]):
      Object.keys(meshes).map(name=>[name,vehicleTracks.poses[name][k],[1,1,1]]);
    const simple=Boolean(el('simpleBodies')?.checked);
    contactShadows?.(c,index,instances,egoYaw);
    observed?.retain(instances);
    for(const [name,p,dims,o] of instances){
      if(!p)continue;
      if(o?.body){observed.draw(o,c,index,egoYaw,simple);continue;}
      uniforms(mesh,c,index);
      const {vao,count}=meshes[name];gl.uniform3fv(scale,dims);
      gl.uniform3fv(origin,world(p[0],p[1],0,index));
      gl.uniform2f(heading,Math.sin(egoYaw+p[2]),Math.cos(egoYaw+p[2]));
      gl.bindVertexArray(vao);gl.drawArrays(gl.TRIANGLES,0,count);
    }
    // Keep scene occlusion on the surrounding vehicles.
    gl.stencilFunc(gl.EQUAL,1,255);gl.stencilMask(0);gl.depthMask(false);
    gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    uniforms(foreground,c,index);gl.uniform1i(foreground.preview,previewDraw);
    gl.bindVertexArray(gsVAO);gl.drawElements(gl.POINTS,drawCount,gl.UNSIGNED_INT,0);
    gl.depthMask(true);gl.stencilMask(255);gl.disable(gl.STENCIL_TEST);
    // The ego mesh shares vehicle depth but is drawn over the completed background.
    gl.disable(gl.BLEND);
    if(showEgo)egoCar.draw(c,index,k,egoYaw);
    gl.disable(gl.SCISSOR_TEST);gl.disable(gl.DEPTH_TEST);
  }};
}

// Fit the image only to the visible part of the rigid mesh. Box corners
// beyond a pillar's field of view can otherwise displace the entire image.
function vehicleSurfaceFit(photo,size,vertices){
  const [x,y,w,h]=photo.rect;
  if(!vertices||w<42||h<30)return photo.affine;
  const [f,k]=photo.lens,a=photo.axes,e=photo.eye;
  let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity;
  for(let i=0;i<vertices.length;i+=8){
    const X=vertices[i]*size[0]-e[0],Y=vertices[i+1]*size[1]-e[1],Z=vertices[i+2]*size[2]-e[2];
    const d=X*a[2]+Y*a[5]+Z*a[8];
    if(d<.15)continue;
    const qx=X*a[0]+Y*a[3]+Z*a[6],qy=X*a[1]+Y*a[4]+Z*a[7];
    const s=2*f/(d+Math.sqrt(d*d+4*k*(qx*qx+qy*qy)));
    const u=319.5+s*qx,v=207.5+s*qy;
    if(u<0||u>=640||v<0||v>=416)continue;
    left=Math.min(left,u);right=Math.max(right,u);
    top=Math.min(top,v);bottom=Math.max(bottom,v);
  }
  if(!(right>left&&bottom>top))return photo.affine;
  const out=photo.affine.slice();
  function align(i,min,max,origin,length,bound){
    const clippedStart=origin<3,clippedEnd=origin+length>=bound-2;
    if(clippedStart||clippedEnd){
      if(clippedStart&&clippedEnd)return;
      const shift=clippedStart?origin+length-max:origin-min;
      if(Math.abs(shift)<length*.10){out[i]=1;out[i+2]=shift}
      return;
    }
    const gain=length/(max-min);
    if(gain<.76||gain>1.32)return;
    out[i]=gain;out[i+2]=origin-min*gain;
  }
  align(0,left,right,x,w,640);align(1,top,bottom,y,h,416);
  return out;
}

function observedBodyRenderer(meshes){
  const projectionCache=new WeakMap();
  const body=program(`#version 300 es
    layout(location=0)in vec3 pos;layout(location=1)in vec3 tint;layout(location=2)in vec2 material;
    uniform vec3 origin,eye,size;uniform mat3 axes;uniform vec2 heading,resolution;uniform float focal,roof[17];uniform bool fixedBody;
    out vec3 point,color,viewer;flat out int kind;
    void main(){
      point=vec3(pos.xy*size.xy,pos.z);kind=int(material.x+.5);color=tint;
      float radius=clamp(size.y*.074,.29,.42);
      if(fixedBody)point.z*=size.z;
      else if(kind==0)point.z*=radius;
      else{
        int station=clamp(int(round((pos.y+.5)*16.)),0,16);
        float dy=abs(point.y)-size.y*.30;
        float sill=.32+sqrt(max(0.,radius*radius*1.2769-dy*dy));
        point.z=mix(sill,roof[station],pos.z);
      }
      mat2 rot=mat2(heading.y,-heading.x,heading.x,heading.y);
      viewer=vec3(transpose(rot)*(eye-origin).xy,eye.z-origin.z);
      vec3 q=axes*(origin+vec3(rot*point.xy,point.z)-eye);
      gl_Position=vec4(2.*focal*q.xy/resolution,q.z-.8,q.z);
    }`,`#version 300 es
    precision highp float;in vec3 point,color,viewer;flat in int kind;out vec4 result;
    uniform vec3 paint,sourceEye;uniform mat3 sourceBasis;uniform vec2 lens;
    uniform vec4 affine,rect;uniform bool hasPhoto;uniform sampler2D patchMap;
    uniform int surfaceKind;
    uniform vec3 size;
    // Anchor all details to the vehicle mesh so they remain attached on orbit.
    float strip(float x,float radius){
      float aa=clamp(fwidth(x)*.65,.002,.04);
      return 1.-smoothstep(radius-aa,radius+aa,abs(x));
    }
    vec3 material(vec3 n){
      vec3 p=point/size;
      float x=abs(p.x), z=p.z;
      vec3 rubber=vec3(.075,.088,.10);
      vec3 metal=vec3(.34,.38,.40);
      vec3 lamp=vec3(.65,.14,.08);
      vec3 glass=mix(vec3(.08,.12,.15),vec3(.28,.35,.38),smoothstep(.43,.93,z));
      vec3 shell=mix(vec3(dot(paint,vec3(.27,.58,.15))),paint,.63);
      shell=clamp(shell*1.18+vec3(.055,.061,.073),.11,.92);
      vec3 base=kind==4?shell:color;
      if(surfaceKind==3){
        // Box truck. Roll-up door, aluminium frame, rear underride bar,
        // cab, windows and running gear use the existing cargo geometry.
        vec3 panel=vec3(.75,.775,.79);
        if(kind==6)return color*(.88+.14*n.z);
        if(z<.208 || (x>.42&&z<.28&&abs(n.x)>.85)){
          base=color;
          if(abs(n.y)>.90&&p.y<-.43)base=mix(metal,rubber,strip(z-.138,.036));
        }else if(p.y<.273){
          base=panel;
          if(n.y<-.88){
            float door=strip(x,.429)*strip(z-.634,.301);
            float grooves=strip(fract((z-.34)*10.+.5)-.5,.064)*door;
            base=mix(vec3(.58,.63,.66),vec3(.815,.83,.84),door);
            base-=vec3(.1)*grooves;
            base=mix(base,metal,max(strip(x-.445,.017),strip(z-.311,.018)));
            base=mix(base,rubber,strip(z-.375,.021)*strip(x,.104));
            base=mix(base,rubber,strip(z-.259,.047));
            base=mix(base,lamp,strip(x-.385,.071)*strip(z-.256,.029));
            base=mix(base,metal,strip(z-.983,.018));
            base=mix(base,vec3(.87,.89,.88),strip(x-.36,.047)*strip(z-.927,.021));
            base=mix(base,vec3(.47,.5,.51),strip(x-.287,.011)*strip(z-.62,.277)*.55);
          }else if(abs(n.x)>.85){
            base=mix(base,metal,.77*max(strip(z-.245,.024),strip(p.y+.486,.013)));
            base=mix(base,vec3(.86),strip(z-.965,.012));
          }
        }else{
          base=panel*.96;
          float windowZone=strip(z-.667,.112)*strip(p.y-.401,.109);
          if(n.y>.8)windowZone*=strip(x,.409);
          base=mix(base,glass,windowZone);
          if(n.y>.8){
            base=mix(base,rubber,strip(x,.303)*strip(z-.355,.088));
            base=mix(base,vec3(.94,.93,.85),strip(x-.37,.077)*strip(z-.351,.047));
          }
        }
      }else if(surfaceKind==2){
        // Pickup front fascia and glazing. Keep wheels and bed materials.
        if(kind==4)base=mix(shell,vec3(.72,.75,.765),.40);
        if(n.y>.91&&p.y>.455){
          base=mix(base,rubber,strip(x,.313)*strip(z-.427,.119));
          base=mix(base,metal,strip(z-.446,.019)*strip(x,.311));
          base=mix(base,metal,strip(z-.278,.039));
          base=mix(base,vec3(.91,.90,.82),strip(x-.377,.074)*strip(z-.48,.056));
        }
        if(z>.71&&kind!=4)base=glass;
        float hub=length(vec2(abs(p.y)*5.75-1.845,z*1.99-.414));
        if(hub<.304&&x>.50){
          base=mix(vec3(.24,.27,.29),vec3(.64,.67,.69),strip(hub-.26,.023));
          base=mix(base,vec3(.65,.67,.68),strip(hub,.11));
        }
      }else{
        if(kind==2)base=glass;
        if(kind==4){
          base*=.90+.16*smoothstep(.12,.75,z);
          if(abs(n.y)>.52&&abs(p.y)>.38){
            float mask=strip(x-.34,.106)*strip(z-.515,.048);
            base=mix(base,p.y<0.?lamp:vec3(.87,.89,.84),mask);
            base=mix(base,rubber,strip(x,.283)*strip(z-.28,.035));
          }
        }
      }
      float light=.84+.17*max(0.,n.z)+.075*n.x+.024*n.y;
      return clamp(base*light,0.,1.);
    }

    void main(){
      vec3 n=normalize(cross(dFdx(point),dFdy(point)));
      if(dot(n,viewer-point)<0.)n=-n;
      vec3 base=(kind==4?paint:color)*(.72+.22*max(0.,n.z)+.1*abs(n.x));
      if(surfaceKind!=0)base=material(n);
      if(hasPhoto&&kind!=6){
        vec3 q=sourceBasis*(point-sourceEye);
        float s=2.*lens.x/max(.01,q.z+sqrt(max(.0001,q.z*q.z+4.*lens.y*dot(q.xy,q.xy))));
        vec2 uv=((vec2(319.5,207.5)+q.xy*s)*affine.xy+affine.zw-rect.xy+.5)/rect.zw;
        if(q.z>.1&&all(greaterThanEqual(uv,vec2(0)))&&all(lessThanEqual(uv,vec2(1)))){
          vec4 pix=texture(patchMap,uv);
          float support=smoothstep(.05,.45,dot(n,normalize(sourceEye-point)));
          base=mix(base,pix.rgb,.93*pix.a*support);
        }
      }
      result=vec4(base,1.);
    }`);
  const u=Object.fromEntries(["origin","heading","size","fixedBody","roof[0]","paint","sourceEye","sourceBasis","lens","affine","rect","surfaceKind","hasPhoto","patchMap"].map(n=>[n,gl.getUniformLocation(body.program,n)]));
  const textures=new Map();
  return {
    retain(instances){
      const ids=new Set(instances.map(v=>v[3]?.id));
      for(const [id,t] of textures)if(!ids.has(id)){gl.deleteTexture(t.tex);textures.delete(id);}
    },
    draw(o,c,index,egoYaw,simple){
      const a=o.body,p=o.pose,f=simple?null:a.photo;
      uniforms(body,c,index);
      gl.uniform1i(u.surfaceKind,a.shape==='cargo'?3:a.shape==='pickup'?2:1);
      gl.uniform3fv(u.origin,world(p[0],p[1],0,index));
      gl.uniform2f(u.heading,Math.sin(egoYaw+p[2]),Math.cos(egoYaw+p[2]));
      gl.uniform1i(u.fixedBody,Boolean(a.shape));gl.uniform3fv(u.size,a.size);
      gl.uniform1fv(u["roof[0]"],a.roof);gl.uniform3fv(u.paint,a.paint);
      gl.uniform1i(u.hasPhoto,Boolean(f));gl.uniform1i(u.patchMap,7);
      if(f){
        let t=textures.get(o.id);
        gl.activeTexture(gl.TEXTURE7);
        if(!t){
          t={tex:gl.createTexture()};textures.set(o.id,t);gl.bindTexture(gl.TEXTURE_2D,t.tex);
          for(const opt of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,opt,gl.LINEAR);
          for(const opt of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,opt,gl.CLAMP_TO_EDGE);
        }else gl.bindTexture(gl.TEXTURE_2D,t.tex);
        if(t.last!==f){
          const raw=Uint8Array.from(atob(f.rgba),ch=>ch.charCodeAt(0));
          gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
          gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB5_A1,...f.size,0,gl.RGBA,gl.UNSIGNED_SHORT_5_5_5_1,new Uint16Array(raw.buffer));
          gl.pixelStorei(gl.UNPACK_ALIGNMENT,4);t.last=f;
        }
        gl.uniform3fv(u.sourceEye,f.eye);gl.uniformMatrix3fv(u.sourceBasis,false,f.axes);
        gl.uniform2fv(u.lens,f.lens);
        let mapping=projectionCache.get(a);
        if(!mapping){
          mapping=vehicleSurfaceFit(f,a.size,meshes[a.shape]?.vertices);
          projectionCache.set(a,mapping);
        }
        gl.uniform4fv(u.affine,mapping);gl.uniform4fv(u.rect,f.rect);
        gl.activeTexture(gl.TEXTURE0);
      }
      const geometry=meshes[a.shape||"observed"];
      gl.bindVertexArray(geometry.vao);gl.drawArrays(gl.TRIANGLES,0,geometry.count);
      if(a.shape==='cargo'){
        gl.bindVertexArray(meshes.cargoTreads.vao);gl.drawArrays(gl.TRIANGLES,0,meshes.cargoTreads.count);
      }
    }
  };
}
