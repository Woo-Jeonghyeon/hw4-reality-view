/* Isolated road registration tool. It never edits the vehicle rig, track data or GS maps. */
(() => {
  'use strict';
  const dir = new URL('.',document.currentScript.src);
  const button = document.getElementById('manualRoad');
  if (!button) return;
  const scripts = new Map();
  function asset(name) {
    if(['projection.js','camera_crops.js'].includes(name)&&typeof script==='function')
      return script('fixed_calibration/joint_fit/manual_road/'+name);
    if (scripts.has(name)) return scripts.get(name);
    const job = new Promise((resolve,reject) => {
      const s = document.createElement('script');
      s.src = new URL(name,dir);
      s.onload = resolve;
      s.onerror = () => {scripts.delete(name); s.remove(); reject(Error(name+' 파일을 읽지 못했어요.'));};
      document.head.append(s);
    });
    scripts.set(name,job);
    return job;
  }

  const vertex = `#version 300 es
  void main(){
    vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);
    gl_Position=vec4(p,0.,1.);
  }`;
  const fragment = `#version 300 es
  precision highp float;
  precision highp int;
  uniform sampler2D source;
  uniform vec2 atlas;
  uniform float startRow;
  uniform mat3 inverseRoad;
  uniform vec3 centers[6];
  uniform mat3 rot[6];
  uniform vec2 lens[6];
  uniform mat3 adjust[6];
  uniform vec4 omit[2];
  uniform vec3 lateral;
  uniform vec4 region;
  uniform vec2 viewportPx;
  uniform int focus;
  uniform bool showCameras;
  uniform mat3 roadProjection;
  uniform vec3 nearPaint;
  uniform int nearMode;
  const vec3 colors[6]=vec3[6](vec3(68,218,206),vec3(248,173,65),vec3(78,155,255),
    vec3(192,142,255),vec3(250,114,149),vec3(192,221,80));
  out vec4 result;
  vec2 projectCam(int i,vec2 p,out float z){
    vec3 q=rot[i]*(vec3(p,0.)-centers[i]);
    z=q.z;
    float denom=z+sqrt(max(.0001,z*z+4.*lens[i].y*dot(q.xy,q.xy)));
    return vec2(319.5,207.5)+q.xy*(2.*lens[i].x/max(.01,denom));
  }
  bool inBox(vec2 p,vec4 b){
    return all(greaterThanEqual(p,b.xy)) && all(lessThanEqual(p,b.zw));
  }
  bool eligible(int i,vec2 uv,float z,float d,float side,bool road){
    float u=uv.x, v=uv.y;
    if (i==0||i==1) {
      float e=min(min(u-12.,627.-u),min(v-(i==0?248.:238.),400.-v));
      float w=clamp(e/36.,0.,1.)*clamp((37.-d)/12.,0.,1.)/(1.+.013*d*d);
      return w>.018 && z>=1.2 && !(i==1&&v<252.&&u>567.) && side> -3. && side<15.4 && road;
    }
    if (i==2) return z>1.2&&u>12.&&u<626.&&v>249.&&v<395.&&d<29.&&side> -13.&&side<15.4&&!inBox(uv,omit[0]);
    if (i==5) return z>.25&&u>40.&&u<600.&&v>158.&&v<330.-.00094*(u-320.)*(u-320.);
    return z>.25&&u>(i==3?52.:14.)&&u<(i==3?626.:588.)&&v>298.&&v<405.&&(i!=3||!inBox(uv,omit[1]));
  }
  void main(){
    vec2 pixel=vec2(mod(gl_FragCoord.x,viewportPx.x),viewportPx.y-gl_FragCoord.y);
    vec2 outPx=region.xy+pixel*region.zw/viewportPx-.5;
    bool after=gl_FragCoord.x>=viewportPx.x;
    result=vec4(17./255.,19./255.,21./255.,1.);
    vec3 world=inverseRoad*vec3(outPx,1.);
    if (world.z<=1./60.) return;
    vec2 metric=world.xy/world.z;
    float side=dot(lateral,vec3(metric,1.));
    float d=length(metric);
    // In the repeater comparison keep the pillar fixed on BOTH sides.
    // The upper/lower source order swaps at road row 270, with no cross-fade.
    // Focus 7 shows the same expanded seam but starts from a fully unmodified rig.
    bool seam=focus==4||focus==7, compareRR=focus==4||focus==6;
    for (int j=0;j<6;j++) {
      if (seam&&j>=2) break;
      int i=seam?((j==0)==(outPx.y<270.)?1:4):j;
      if (!seam&&!compareRR&&focus!=0&&i!=0&&i!=focus) continue;
      vec3 p=(after||nearMode==1||(compareRR&&i!=4))?adjust[i]*vec3(outPx,1.):world;
      if (i==4 && after && nearMode!=0 && metric.x<nearPaint.z) {
        float delta=nearPaint.x*(1.-smoothstep(nearPaint.y,nearPaint.z,metric.x));
        p=adjust[i]*roadProjection*vec3(metric+vec2(delta,0.),1.);
      }
      if (p.z<=0.) continue;
      float z;
      vec2 uv=projectCam(i,p.xy/p.z,z);
      if (uv.x<1.||uv.x>638.||uv.y<startRow+1.||uv.y>414.||z<=.1)continue;
      vec2 origin=vec2(float(i%3)*640.,float(i/3)*(416.-startRow)-startRow);
      bool road=texelFetch(source,ivec2(origin+floor(uv+.5)),0).a>.75;
      bool ok=(focus==0||focus==6)?eligible(i,uv,z,d,side,road):
        (road&&z>1.2&&uv.x>8.&&uv.x<631.&&uv.y>202.&&uv.y<405.);
      if(seam&&i==4)ok=z>.25&&uv.x>14.&&uv.x<588.&&uv.y>248.&&uv.y<405.&&length(p.xy/p.z)<7.2;
      if (!ok) continue;
      result=vec4(textureLod(source,(origin+uv+.5)/atlas,0.).rgb,1.);
      if(showCameras)result.rgb=mix(result.rgb,colors[i]/255.,.62);
      return;
    }
  }`;

  // Matrices in the exported file are row-major, GLSL uniforms are column-major.
  const flat=(a)=>a.flatMap(x=>Array.isArray(x)?x:[x]);
  const transpose=m=>m[0].map((_,j)=>m.map(r=>r[j]));
  const product=(m,n)=>m.map(row=>transpose(n).map(col=>row.reduce((s,x,i)=>s+x*col[i],0)));

  function groundUV(inv,a) {
    if (!a) return inv;
    const sh=a.slope,b=a.dx+(1-a.width)*a.x0-sh*a.pivot;
    const adjust=[[1/a.width,-sh/a.width,(sh*a.dy-b)/a.width],[0,1,-a.dy],[0,0,1]];
    return product([[1,0,-a.east],[0,1,-a.north],[0,0,1]],product(inv,adjust));
  }
  function forward(p,a,proj){
    if(!a)return p;
    let [x,y]=p;
    if(a.east||a.north){
      const h=product(proj.projection,product([[1,0,a.east],[0,1,a.north],[0,0,1]],proj.inverse));
      const q=h.map(row=>row[0]*x+row[1]*y+row[2]);
      x=q[0]/q[2]; y=q[1]/q[2];
    }
    return [a.x0+a.width*(x-a.x0)+a.slope*(y-a.pivot)+a.dx,y+a.dy];
  }
  function renderer(canvas,p) {
    const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false,stencil:false,preserveDrawingBuffer:true});
    if(!gl)throw Error('WebGL 2를 시작할 수 없어요. 아래 비교 영상을 확인해 주세요.');
    const program=gl.createProgram();
    for (const [kind,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
      const s=gl.createShader(kind); gl.shaderSource(s,src);gl.compileShader(s);
      if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
      gl.attachShader(program,s);gl.deleteShader(s);
    }
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const names=new Map();
    const loc=name=>{if(!names.has(name)) names.set(name,gl.getUniformLocation(program,name));return names.get(name);};
    gl.uniform3fv(loc('centers[0]'),p.camera.flatMap(c=>c.location));
    gl.uniformMatrix3fv(loc('rot[0]'),false,p.camera.flatMap(c=>c.rotation));
    gl.uniform2fv(loc('lens[0]'),p.camera.flatMap(c=>c.fk));
    gl.uniformMatrix3fv(loc('inverseRoad'),false,flat(transpose(p.inverse)));
    gl.uniformMatrix3fv(loc('roadProjection'),false,flat(transpose(p.projection)));
    const rr=window.hw4FixedRoad.right_repeater_inverse_m;
    gl.uniform3f(loc('nearPaint'),rr.shift,rr.inner,rr.outer);
    gl.uniform1f(loc('startRow'),p.cropTop);
    gl.uniform1i(loc('source'),0);
    const tex=gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,tex);
    for(const param of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,param,gl.LINEAR);
    for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,param,gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
    let resources=false;
    return {
      upload(bitmap) {
        if(!resources){
          gl.uniform2f(loc('atlas'),bitmap.width,bitmap.height);
          gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,bitmap.width,bitmap.height);
          resources=true;
        }
        gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);
      },
      draw(settings,frame,crop,focus,tint=false,nearMode=0){
        gl.viewport(0,0,canvas.width,canvas.height);
        gl.uniform2f(loc('viewportPx'),canvas.width/2,canvas.height);
        gl.uniform4fv(loc('region'),crop);
        gl.uniformMatrix3fv(loc('adjust[0]'),false,p.camera.flatMap(c=>flat(transpose(groundUV(p.inverse,settings[c.name])))));
        gl.uniform4fv(loc('omit[0]'),[...frame.left_pillar,...frame.left_repeater]);
        gl.uniform3fv(loc('lateral'),frame.lateral);
        gl.uniform1i(loc('focus'),focus);
        gl.uniform1i(loc('nearMode'),nearMode);
        gl.uniform1i(loc('showCameras'),tint?1:0);
        gl.drawArrays(gl.TRIANGLES,0,3);
      }
    };
  }

  const names=['왼쪽 리피터','왼쪽 필러','오른쪽 필러','오른쪽 리피터'];
  const rpLabels={physical:'기존 물리',first:'1차',recent:'직전'};
  let right,profile='first',enteredRR=false,pillarChosen=false;
  const paint=['자차 쪽 노란선','건너편 노란선','오른쪽 흰 실선'];
  const sliders=[
    ['dx','가로 이동',-65,65,.1,1,'px'],
    ['dy','세로 이동',-32,32,.1,1,'px'],
    ['slope','기울기',-.45,.45,.005,3,''],
    ['width','가로 배율',.8,1.2,.005,3,'×'],
    ['east','노면 좌우',-1,1,.01,2,'m'],
    ['north','노면 전후',-1,1,.01,2,'m']
  ];
  const panel=document.createElement('dialog');
  panel.id='alignPanel';
  panel.setAttribute('aria-labelledby','alignTitle');
  panel.innerHTML=`
    <div class="al-head">
      <div><h2 id="alignTitle">카메라별 노면 정합</h2><p id="alIntro">전방 기준 · 640×360 · 노면 조각에만 적용</p></div>
      <div class="al-flex"><a id="alMovie" href="fixed_calibration/joint_fit/near_combined_road_20s.mp4" target="_blank" rel="noopener">비교 영상</a>
      <button id="alClose" type="button" aria-label="정합 창 닫기">닫기</button></div>
    </div>
    <div class="al-flex" id="alCombined" hidden>
      <div class="al-group" aria-label="노면 표시 영역" role="group">
        <button type="button" data-part="0">전체 노면</button><button type="button" data-part="1">왼쪽 확대</button><button type="button" data-part="2">오른쪽 접합부</button>
      </div>
      <label><input id="alPhysical" type="checkbox"> 왼쪽에 물리 캘리</label>
      <label><input id="alSingle" type="checkbox"> 보정 후만 크게</label>
      <label><input id="alTint" type="checkbox"> 카메라별 색상</label>
      <button type="button" id="alReturn">개별 조정으로</button>
    </div>
    <div class="al-flex" id="alLegend" hidden>
      <span style="--cam:#44dace">전방</span><span style="--cam:#4e9bff">왼쪽 필러</span><span style="--cam:#c08eff">왼쪽 리피터</span>
      <span style="--cam:#f8ad41">오른쪽 필러</span><span style="--cam:#fa7295">오른쪽 리피터</span><span style="--cam:#c0dd50">후방</span>
    </div>
    <div class="al-flex al-select">
      <button id="alCombine" type="button" title="좌우 필러와 리피터의 고정 보정값으로 전체 비교">6카메라 통합</button>
      <div class="al-group" role="group" aria-label="조정할 카메라">${names.map((s,i)=>`<button type="button" data-lens="${i}">${s}</button>`).join('')}</div>
      <div class="al-group" role="group" aria-label="표시 범위"><button type="button" data-detail="0">전체</button><button type="button" data-detail="1">접합부 확대</button></div>
      <div class="al-group"><button id="alRuler" type="button" aria-pressed="false">두 점으로 연장</button>
        <button id="alVertex" type="button">V자 표식 보기</button></div>
      <label><input id="alGuide" type="checkbox" checked> 가이드</label>
    </div>
    <div class="al-flex" id="alProfiles" hidden>
      <span>오른쪽 필러</span>
      <div class="al-group" role="group" aria-label="오른쪽 필러 설정">
        <button type="button" data-rig="physical">기존 물리</button>
        <button type="button" data-rig="first">1차 설정</button>
        <button type="button" data-rig="recent">직전 설정</button>
      </div>
      <div class="al-group" id="alMatches">
        <button type="button" data-at="37">1.23초 · 횡단보도</button>
        <button type="button" data-at="413">13.77초 · 점선</button>
        <button type="button" data-at="507">16.90초 · 화살표</button>
        <button type="button" id="alMatch">다음 지점</button>
      </div>
      <a href="fixed_calibration/joint_fit/near_combined_road_20s.mp4" target="_blank" rel="noopener">최종 통합 20초 영상</a>
    </div>
    <div class="al-pair"><b id="alBefore">기존 물리 캘리</b><b id="alName">수동 보정</b></div>
    <div id="alStage">
      <div id="alImage"><canvas id="alView" width="1280" height="448" aria-label="기존 물리 캘리와 수동 정합 비교"></canvas>
      <canvas id="alOverlay" width="1280" height="448" aria-hidden="true"></canvas></div>
      <div id="alWait" role="status">원본 카메라를 불러오는 중…</div>
    </div>
    <div id="alEvidence" class="al-flex">
      <span id="alFront"><i></i>전방</span><span id="alExtension"><i class="dash"></i>연장</span><span id="alSide"><i class="side"></i>측면</span><span id="alScore"></span>
    </div>
    <div class="al-flex al-scrub">
      <button type="button" id="alPlay">재생</button>
      <button type="button" id="alPrev" aria-label="이전 프레임">‹</button>
      <button type="button" id="alNext" aria-label="다음 프레임">›</button>
      <input id="alTick" type="range" min="0" max="599" step="1" value="112" aria-label="20초 시간 이동">
      <output id="alStamp" for="alTick"></output>
    </div>
    <div class="al-flex al-jump">${[[37,'횡단보도'],[44,'교차로'],[112,'노란선'],[217,'왼쪽 연석'],[340,'오른쪽 실선'],[413,'점선'],[497,'후반 차선'],[599,'마지막']].map(([k,s])=>`<button type="button" class="${k===37||k===413?'al-joint':''}" data-at="${k}">${(k/30).toFixed(2)}초 · ${s}</button>`).join('')}
      <span id="alTotals"></span><button id="alWorst" type="button" title="선택 카메라에서 보정 뒤 선 사이 간격이 가장 큰 프레임을 엽니다."></button>
    </div>
    <div class="al-tune">
      <div class="al-sliders">${sliders.map(([id,label,min,max,step])=>`<label>${label}<input type="range" data-field="${id}" min="${min}" max="${max}" step="${step}"><output id="al_${id}"></output></label>`).join('')}</div>
      <div class="al-flex al-reset">
        <button id="alZero" type="button">선택 보정 끄기</button>
        <button id="alDefault" type="button">권장값 복원</button>
        <button id="alExport" type="button">설정 저장</button>
        <button id="alImport" type="button">불러오기</button>
        <input type="file" id="alFile" accept=".json,application/json" hidden>
      </div>
    </div>
    <div class="al-note" id="alHelp"></div>`;
  document.body.append(panel);
  const $=id=>panel.querySelector('#al'+id);
  const fields=[...panel.querySelectorAll('[data-field]')];
  const controls=[...panel.querySelectorAll('input,button:not(#alClose)')];
  let proj,crops,gpu,settings,ready=false,busy=false,playing=false,seq=112,selected=0,detail=true;
  let token=0,last=-1,clock0,anchor,raf=0;
  let combined=false,part=0;
  const sections=[[0,108,640,252],[40,151,238,190],[340,160,238,190]];
  const defaultFilm=$('Movie').getAttribute('href');
  function syncMode(){
    panel.classList.toggle('combined',combined);
    const single=combined&&$('Single').checked;
    panel.classList.toggle('single',single);
    $('Combined').hidden=!combined;
    $('Legend').hidden=!combined||!$('Tint').checked;
    $('Movie').href=combined?'fixed_calibration/joint_fit/near_combined_road_20s.mp4':defaultFilm;
    panel.querySelector('#alignTitle').textContent=combined?'6카메라 노면 통합':'카메라별 노면 정합';
    if(!combined){syncSliders();return;}
    $('Before').textContent=$('Physical').checked?'기존 물리 캘리':'직전 통합 보정';
    $('Name').textContent='전방 기준으로 오른쪽 리피터 보정';
    $('Intro').textContent='전방·후방 고정  ·  오른쪽 필러 1차 설정  ·  640×360  ·  20초';
    $('View').setAttribute('aria-label',single?$('Name').textContent:$('Before').textContent+' / '+$('Name').textContent);
    $('Help').textContent=part===2?'오른쪽 필러와 리피터가 본 영역을 넓혀 같은 높이에서 이었어요. 양쪽 모두 같은 범위예요.':
      '검은 곳은 현재 프레임의 노면 표시 범위 밖이에요. 통합 비교에는 고정값을 쓰고, 개별 조정에서 바꾼 값은 별도로 유지해요.';
    panel.querySelectorAll('[data-part]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.part)===part));
    selectButtons();
  }
  function setMode(on){
    clearRuler();combined=on;part=0;
    if(ready){syncMode();draw();}
  }
  let ruler=false,marks=[],activeCrop=null;
  const defaultData=a=>({...a,dx:0,dy:0,east:0,north:0,slope:0,width:1});
  const frames=new Map();
  const copy=o=>JSON.parse(JSON.stringify(o));
  function selectButtons() {
    panel.querySelectorAll('[data-lens]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.lens)===selected));
    panel.querySelectorAll('[data-detail]').forEach(b=>b.setAttribute('aria-pressed',Boolean(Number(b.dataset.detail))===detail));
    panel.querySelectorAll('[data-at]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.at)===seq));
  }
  function anchorName(){
    return Object.keys(rpLabels).find(key=>Object.entries(right.profiles[key].right_pillar)
      .every(([field,v])=>settings.right_pillar[field]===v))||'';
  }
  function chooseAnchor(key){
    profile=key;
    pillarChosen=true;
    const chosen=copy(right.profiles[key]);
    settings.right_pillar=chosen.right_pillar;
    if(enteredRR)settings.right_repeater=chosen.right_repeater;
  }
  function startRR(){
    if(enteredRR)return;
    enteredRR=true;
    if(!pillarChosen)chooseAnchor('first');
    else settings.right_repeater=copy(right.profiles[anchorName()||profile].right_repeater);
  }
  function syncSliders(){
    const a=settings[proj.keys[selected]];
    fields.forEach((field,j)=>{
      const [id,,, , ,digits,unit]=sliders[j];
      field.value=a[id];
      $('_'+id).textContent=a[id].toFixed(digits)+(unit?' '+unit:'');
    });
    const rr=selected===3;
    const anchor=anchorName();
    $('Profiles').hidden=selected<2;
    $('Matches').hidden=!rr;
    $('Vertex').hidden=selected>=2;
    $('Before').textContent=rr?'리피터 보정 전':'기존 물리 캘리';
    $('Name').textContent=rr?'리피터 보정 후  /  오른쪽':selected===2?'오른쪽 필러  /  '+(rpLabels[anchor]||'직접 조정'):'수동 보정  /  '+names[selected];
    $('Intro').textContent=(rr?'양쪽 필러 고정 · '+(rpLabels[anchor]||'직접 조정'):'전방 기준')+' · 640×360 · 노면 비교에만 적용';
    $('View').setAttribute('aria-label',rr?'오른쪽 필러를 고정한 리피터 보정 전후':'기존 물리 캘리와 수동 정합 비교');
    panel.querySelectorAll('[data-rig]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.rig===anchor));
    refreshSummary();
    $('Help').textContent='노면 좌표는 오른쪽과 전방이 + 방향이고 화면은 오른쪽과 아래가 + 방향이에요. 기울기는 '+a.pivot+'행, 배율은 '+a.x0+'열 기준이에요. 이번 조정은 20초 노면 비교에만 적용돼요.';
    if(rr)$('Help').textContent='확대 화면은 위쪽 필러와 아래쪽 리피터를 같은 경계에서 이어요. 필러 설정을 누르면 짝이 되는 리피터 값도 불러와요. 표시한 17쌍은 두 원본에서 직접 확인한 좌표예요.';
    selectButtons();
  }
  function status(text){
    $('Wait').hidden=!text;
    $('Wait').textContent=text||'';
  }
  function paused(){
    playing=false;
    cancelAnimationFrame(raf);
    $('Play').textContent='재생';
  }
  function error(e){
    paused();
    status('정합 화면을 열 수 없어요. '+(e.message||e)+' 상단의 비교 영상도 볼 수 있어요.');
  }
  function assetFrame(k){
    if(frames.has(k))return frames.get(k);
    const job=(async()=>{
      const blob=await (await fetch('data:image/webp;base64,'+crops.frames[k])).blob();
      return createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    })();
    frames.set(k,job);
    job.catch(()=>{if(frames.get(k)===job)frames.delete(k)});
    return job;
  }
  function prune(k){
    for(const [i,b] of frames)if(i<k-3||i>k+5){
      frames.delete(i);b.then(im=>im.close(),()=>{});
    }
  }
  // Positions are always defined in the original chase view, before zooming.
  function localXY(p,crop){
    return [(p[0]+.5-crop[0])*640/crop[2],(p[1]+.5-crop[1])*640/crop[2]];
  }
  function drawVertex(ctx,crop,v){
    const dist=[];
    for(const side of [0,1]){
      const p=side?forward(v.p,settings.left_pillar,proj):v.p;
      const q=side?forward(v.r,settings.left_repeater,proj):v.r;
      dist.push(Math.hypot(p[0]-q[0],p[1]-q[1]));
      if(!$('Guide').checked)continue;
      const [x,y]=localXY(p,crop),[u,w]=localXY(q,crop);
      ctx.save();ctx.translate(640*side,0);ctx.beginPath();ctx.rect(0,0,640,ctx.canvas.height);ctx.clip();
      ctx.strokeStyle='white';ctx.lineWidth=1.4;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,w);ctx.stroke();
      for(const [a,b,r,color] of [[x,y,9,'#25e8ff'],[u,w,5.5,'#ff45b0']]){
        ctx.beginPath();ctx.arc(a,b,r,0,2*Math.PI);ctx.strokeStyle='#0d181d';ctx.lineWidth=4;ctx.stroke();
        ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();
      }
      ctx.restore();
    }
    $('Score').textContent='V'+v.number+' · 같은 시각 두 점 사이 거리 '+dist.map(n=>n.toFixed(1)).join(' → ')+' px  (640×360)';
  }
  function clearRuler(){
    marks=[];ruler=false;
    $('Ruler').setAttribute('aria-pressed','false');
    $('Ruler').textContent='두 점으로 연장';
    $('Image').style.cursor='';
  }
  function drawRuler(ctx,crop){
    $('Front').lastChild.nodeValue='직접 찍은 두 점';
    $('Side').hidden=true;
    $('Extension').hidden=false;
    if(marks.length<2)$('Score').textContent='한쪽 화면의 같은 차선 위에 '+(marks.length?'두 번째':'첫 번째')+' 점을 찍어 주세요.';
    else $('Score').textContent='두 화면의 같은 위치를 지나는 기준선이에요. 다시 누르면 새로 그려요.';
    for(let i=0;i<2;i++){
      const points=marks.map(p=>localXY(p,crop));
      ctx.save();ctx.translate(640*i,0);ctx.beginPath();ctx.rect(0,0,640,ctx.canvas.height);ctx.clip();
      if(points.length===2){
        const [[x,y],[u,v]]=points;
        const scale=1200/Math.max(.001,Math.hypot(u-x,v-y));
        ctx.beginPath();ctx.moveTo(x-scale*(u-x),y-scale*(v-y));
        ctx.lineTo(x+scale*(u-x),y+scale*(v-y));ctx.setLineDash([10,7]);
        ctx.lineWidth=2;ctx.strokeStyle='#25e8ff';ctx.stroke();
        ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.setLineDash([]);ctx.stroke();
      }
      for(const [x,y] of points){
        ctx.beginPath();ctx.arc(x,y,4.3,0,2*Math.PI);ctx.fillStyle='#25e8ff';ctx.fill();
        ctx.lineWidth=1.5;ctx.strokeStyle='#122027';ctx.stroke();
      }
      ctx.restore();
    }
  }
  $('Ruler').onclick=()=>{
    paused();
    if(ruler)clearRuler();
    else{
      ruler=true;$('Guide').checked=true;
      $('Ruler').setAttribute('aria-pressed','true');$('Ruler').textContent='직접 그린 선 지우기';
      $('Image').style.cursor='crosshair';
    }
    draw();
  };
  $('Image').addEventListener('click',e=>{
    if(!ruler||!activeCrop||last!==seq)return;
    const b=$('View').getBoundingClientRect();
    const p=[activeCrop[0]+(Math.min(1-1e-9,Math.max(0,(e.clientX-b.left)/b.width))*2%1)*activeCrop[2]-.5,
             activeCrop[1]+(e.clientY-b.top)*activeCrop[3]/b.height-.5];
    if(marks.length===2)marks=[];
    if(marks.length===0||Math.hypot(marks[0][0]-p[0],marks[0][1]-p[1])>=2)marks.push(p);
    draw();
  });
  $('Vertex').onclick=()=>{
    const list=proj.frame.map((f,i)=>f.vertex?.example?i:-1).filter(i=>i>=0);
    if(!list.length)return;
    selected=0;detail=true;$('Guide').checked=true;
    syncSliders();goto(list.find(i=>i>seq)??list[0]);
  };
  $('Import').onclick=()=>{$('File').value='';$('File').click();};
  $('File').onchange=async()=>{
    const file=$('File').files[0];
    if(!file)return;
    paused();
    try{
      if(file.size>1e6)throw Error();
      const data=JSON.parse(await file.text());
      if(!data.inputs||Object.keys(proj.inputs).some(key=>data.inputs[key]!==proj.inputs[key]))throw Error();
      const next=copy(proj.params);
      for(const key of proj.keys){
        if(key==='right_repeater'&&!data.adjustments[key]){
          next[key]=defaultData(proj.params[key]);continue;
        }
        const a=data.adjustments[key];
        for(const id of ['pivot','x0'])if(a[id]!==proj.params[key][id])throw Error();
        for(const [id,,lo,hi] of sliders){
          if(!Number.isFinite(a[id])||a[id]<lo||a[id]>hi)throw Error();
          next[key][id]=a[id];
        }
      }
      settings=next;pillarChosen=true;enteredRR=Boolean(data.adjustments.right_repeater)||selected===3;
      profile=anchorName()||'first';clearRuler();syncSliders();draw();
      if(Number.isInteger(data.previewFrame)&&data.previewFrame>=0&&data.previewFrame<600)goto(data.previewFrame);
      $('Help').textContent='저장한 설정을 불러왔어요. '+$('Help').textContent;
    }catch(e){
      $('Help').textContent='불러오지 못했어요. 이 정합 창에서 저장한 JSON을 선택해 주세요. 현재 설정은 유지됩니다.';
    }
  };
  function lineGeometry(pair,c,hor){
    const [a,b,post]=pair;
    const useMeasured=post&&Object.keys(proj.params[c]).every(n=>settings[c][n]===proj.params[c][n]);
    const dot=(line,t)=>hor?[t,line[0]*t+line[1]]:[line[0]*t+line[1],t];
    const pitch=p=>hor?p[0]:p[1];
    const extra=useMeasured?dot(post,post[2]):forward(dot(b,b[2]),settings[c],proj);
    const end=useMeasured?dot(post,post[3]):forward(dot(b,b[3]),settings[c],proj);
    const lo=Math.max(b[2],pitch(extra)),hi=Math.min(b[3],pitch(end));
    const m=(hor?end[1]-extra[1]:end[0]-extra[0])/(pitch(end)-pitch(extra));
    const ib=hor?extra[1]:extra[0],t=(lo+hi)/2,reference=a[0]*t+a[1];
    const prev=Math.abs(b[0]*t+b[1]-reference);
    const next=Math.abs(ib+(t-pitch(extra))*m-reference);
    return {a,b,useMeasured,dot,pitch,extra,end,lo,hi,prev,next};
  }
  function rightPair(obs){
    const p=forward(obs.rp,settings.right_pillar,proj);
    return [obs.rr,forward(obs.rr,settings.right_repeater,proj)].map(q=>({p,q,dist:Math.hypot(p[0]-q[0],p[1]-q[1])}));
  }
  function paintRight(ctx,crop,k){
    $('Front').lastChild.nodeValue='오른쪽 필러';
    $('Side').hidden=false;
    $('Side').lastChild.nodeValue='오른쪽 리피터';
    $('Extension').hidden=true;
    const obs=right.points[k];
    if(!obs){
      $('Score').textContent='이 프레임에는 직접 짚은 대응점이 없어요. 다음 도색 지점으로 이동할 수 있어요.';
      return;
    }
    const title={cross:'횡단보도 모서리',dash:'점선 끝',arrow:'화살표 끝'}[obs.name];
    const pair=rightPair(obs);
    $('Score').textContent=title+' · 두 원본의 위치 차이 '+pair.map(r=>r.dist.toFixed(1)).join(' → ')+' px  (640×360)';
    if(!$('Guide').checked)return;
    pair.forEach(({p,q},i)=>{
      const [x,y]=localXY(p,crop), [u,v]=localXY(q,crop);
      ctx.save();ctx.translate(i*640,0);ctx.beginPath();ctx.rect(0,0,640,ctx.canvas.height);ctx.clip();
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.lineWidth=1.5;ctx.strokeStyle='#fff';ctx.stroke();
      for(const [cx,cy,r,c] of [[x,y,10,'#25e8ff'],[u,v,5.5,'#ff45b0']]){
        ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);ctx.strokeStyle='#0b1016';ctx.lineWidth=4;ctx.stroke();
        ctx.strokeStyle=c;ctx.lineWidth=2;ctx.stroke();
      }
      ctx.restore();
    });
  }
  function refreshSummary(){
    if(selected===3){
      const samples=Object.entries(right.points).map(([k,obs])=>({k:+k,pair:rightPair(obs)}));
      const med=i=>{const a=samples.map(x=>x.pair[i].dist).sort((a,b)=>a-b);return ((a[(a.length-1)>>1]+a[a.length>>1])/2).toFixed(1)};
      $('Totals').textContent=samples.length+'쌍 · 중앙값 '+med(0)+' → '+med(1)+' px';
      const worst=samples.reduce((a,b)=>a.pair[1].dist>=b.pair[1].dist?a:b);
      $('Worst').hidden=false;
      $('Worst').textContent='최대 '+worst.pair[1].dist.toFixed(1)+' px · '+(worst.k/proj.hz).toFixed(2)+'초';
      $('Worst').onclick=()=>{detail=true;$('Guide').checked=true;goto(worst.k)};
      return;
    }
    const results=[],hor=selected===2,key=proj.keys[selected];
    for(let k=0;k<proj.frame.length;k++){
      const pair=proj.frame[k].lines[selected];
      if(!pair)continue;
      const {prev,next,lo,hi,useMeasured}=lineGeometry(pair,key,hor);
      if(hi-lo>=7&&Number.isFinite(next))results.push({prev,next,k,useMeasured});
    }
    $('Worst').hidden=!results.length;
    if(!results.length){$('Totals').textContent='공통 측정 구간 없음';return;}
    function median(field){
      const a=results.map(r=>r[field]).sort((x,y)=>x-y),i=Math.floor(a.length/2);
      return (a.length%2?a[i]:(a[i-1]+a[i])/2).toFixed(1);
    }
    const worst=results.reduce((a,b)=>a.next>=b.next?a:b);
    $('Totals').textContent=results.length+'/600 · '+(hor?'세로':'가로')+(worst.useMeasured?' 중앙값 ':' 예상 중앙값 ')+median('prev')+' → '+median('next')+' px';
    $('Worst').textContent='최대 '+worst.next.toFixed(1)+' px · '+(worst.k/proj.hz).toFixed(2)+'초';
    $('Worst').onclick=()=>{detail=true;$('Guide').checked=true;goto(worst.k)};
  }
  function overlay(f,crop){
    $('Side').hidden=false;
    const cv=$('Overlay'), ctx=cv.getContext('2d');
    ctx.clearRect(0,0,cv.width,cv.height);
    const pair=f.lines[selected], c=proj.keys[selected];
    const isVertex=selected===0&&f.vertex;
    $('Front').lastChild.nodeValue=isVertex?'왼쪽 필러':'전방';
    $('Side').lastChild.nodeValue=isVertex?'왼쪽 리피터':'측면';
    $('Extension').hidden=!!isVertex;
    if(ruler)return drawRuler(ctx,crop);
    if(selected===3)return paintRight(ctx,crop,last);
    if(isVertex)return drawVertex(ctx,crop,f.vertex);
    const hor=selected===2;
    if(!pair){
      $('Score').textContent=paint[selected]+' · 두 카메라에서 같은 도색을 확인하기 어려움';
      return;
    }
    const {a,b,useMeasured,dot,pitch,extra,end,lo,hi,prev,next}=lineGeometry(pair,c,hor);
    $('Score').textContent=paint[selected]+(useMeasured?'':' · 이동한 기준선')+(hi-lo>=7?' · '+(hor?'세로':'가로')+' 차이 '+prev.toFixed(1)+' → '+next.toFixed(1)+' px  (640×360)':' · 겹치는 도색 범위 부족');
    if(!$('Guide').checked)return;
    if(!detail && selected!==0){
      $('Score').textContent='필러 가이드는 접합부 확대에서 볼 수 있어요.';
      return;
    }
    for(const i of [0,1]){
      const offset=i*640,zoom=640/crop[2],h=cv.height;
      const pos=p=>[offset+(p[0]-crop[0]+.5)*zoom,(p[1]-crop[1]+.5)*zoom];
      const q=i?extra:dot(b,b[2]),r=i?end:dot(b,b[3]);
      function line(p0,p1,col,dash=false){
        ctx.beginPath();ctx.setLineDash(dash?(detail?[9,6]:[6,5]):[]);
        ctx.moveTo(...pos(p0));ctx.lineTo(...pos(p1));
        ctx.strokeStyle=col;ctx.lineWidth=detail?2.4:1.55;ctx.stroke();
      }
      ctx.save();ctx.beginPath();ctx.rect(offset,0,640,h);ctx.clip();
      line(q,r,'#ff45b0');
      line(dot(a,a[2]),dot(a,a[3]),'#25e8ff');
      line(dot(a,a[3]),dot(a,pitch(r)),'#25e8ff',true);
      ctx.restore();
    }
  }
  function draw(){
    if(last<0||!ready||!panel.open)return;
    const frame=proj.frame[last];
    const crop=combined?sections[part]:detail?[[54,123,320,224],[0,116,320,134],[320,116,320,134],[335,222,248,126]][selected]:[0,110,640,248];
    const focus=combined?(part===2?7:0):detail?[0,2,1,4][selected]:selected===3?6:0;
    const h=Math.round(crop[3]*640/crop[2]);
    for(const cv of [$('View'),$('Overlay')])if(cv.height!==h)cv.height=h;
    $('Image').style.aspectRatio='1280 / '+h;
    $('Image').style.setProperty('--al-ratio',String(1280/h));
    activeCrop=crop;
    if(combined){
      gpu.draw(window.hw4FixedRoad.adjustments,frame,crop,focus,$('Tint').checked,$('Physical').checked?2:1);
      const cv=$('Overlay');cv.getContext('2d').clearRect(0,0,cv.width,cv.height);
    }else{
      gpu.draw(settings,frame,crop,focus);
      overlay(frame,crop);
    }
    $('Stamp').textContent=(last/proj.hz).toFixed(2)+'초   #'+frame.seq;
    $('View').dataset.frame=last;
    selectButtons();
  }
  async function request(k){
    seq=Math.min(599,Math.max(0,k));$('Tick').value=seq;
    if(!ready||!panel.open||busy)return;
    busy=true;
    const id=token;
    try{
      while(ready&&panel.open&&id===token){
        const n=seq;
        const bitmap=await assetFrame(n);
        if(!panel.open||id!==token)break;
        if(playing || seq===n){
          gpu.upload(bitmap);
          last=n;draw();status('');
        }
        prune(n);
        if(playing)for(let ahead=1;ahead<=3 && n+ahead<600;ahead++)assetFrame(n+ahead);
        if(n===seq)break;
      }
    }catch(e){error(e)}finally{
      busy=false;
      if(panel.open&&id!==token)request(seq);
    }
  }
  function play(){
    if(playing)return paused();
    clearRuler();draw();
    playing=true;
    $('Play').textContent='일시정지';
    anchor=seq===599?0:seq;clock0=performance.now();
    function step(t){
      if(!playing)return;
      const k=(anchor+Math.max(0,Math.floor((t-clock0)*proj.hz/1000)))%600;
      if(k!==seq)request(k);
      raf=requestAnimationFrame(step);
    }
    raf=requestAnimationFrame(step);
  }
  function goto(k){paused();clearRuler();request(k)}
  async function open(all=false){
    if(panel.open){if(ready&&combined!==all)setMode(all);return;}
    combined=all;part=0;clearRuler();
    if(typeof stop==='function')stop();
    panel.showModal();
    if(!ready){
      controls.forEach(b=>b.disabled=true);
      status('원본 카메라와 노면 정보를 불러오는 중…');
      try{
        await Promise.all([asset('projection.js'),asset('camera_crops.js'),asset('repeater.js'),asset('near.js')]);
        right=window.hw4Repeater;
        const base=window.hw4ManualProjection;
        const near=window.hw4NearRR;
        if(!near||Object.keys(base.inputs).some(n=>base.inputs[n]!==near.inputs[n])||
            Object.keys(right.profiles.first.right_repeater).some(n=>right.profiles.first.right_repeater[n]!==near.base[n]))
          throw Error('전방과 리피터의 기준 설정이 달라요.');
        const zeroRR=defaultData(right.profiles.first.right_repeater);
        proj={...base,keys:[...base.keys,'right_repeater'],params:{...base.params,right_repeater:zeroRR}};
        crops=window.hw4ManualCrops;
        if(Object.keys(base.inputs).some(n=>base.inputs[n]!==right.inputs[n])||
           !Object.entries(right.points).every(([k,v])=>base.frame[k]?.seq===v.seq))throw Error('오른쪽 원본 시각과 설정이 달라요.');
        if(proj.frame.length!==600||crops.frames.length!==600||
            Object.keys(proj.inputs).some(n=>proj.inputs[n]!==crops.source[n]))throw Error('캘리와 영상의 버전이 달라요.');
        if(!settings)settings=copy(proj.params);
        gpu=renderer($('View'),proj);
        ready=true;
        controls.forEach(b=>b.disabled=false);
      }catch(e){error(e);return;}
    }
    if(!all&&location.hash==='#manual-right'&&!enteredRR){selected=3;detail=true;seq=413;startRR();}
    syncMode();
    request(seq);
  }
  $('Close').onclick=()=>panel.close();
  panel.addEventListener('close',()=>{token++;paused();prune(-10);});
  panel.addEventListener('keydown',e=>{
    if(e.target.matches('input,button,a'))return;
    if(e.key===' '){e.preventDefault();play();}
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();goto(seq+(e.key==='ArrowRight'?1:-1));}
  });
  panel.querySelectorAll('[data-lens]').forEach(b=>b.onclick=()=>{
    clearRuler();selected=Number(b.dataset.lens);
    if(selected===3)startRR();
    syncSliders();draw();
  });
  panel.querySelectorAll('[data-rig]').forEach(b=>b.onclick=()=>{
    clearRuler();chooseAnchor(b.dataset.rig);syncSliders();draw();
  });
  $('Match').onclick=()=>{
    const list=Object.keys(right.points).map(Number).sort((a,b)=>a-b);
    detail=true;$('Guide').checked=true;goto(list.find(i=>i>seq)??list[0]);
  };
  panel.querySelectorAll('[data-detail]').forEach(b=>b.onclick=()=>{clearRuler();detail=Boolean(Number(b.dataset.detail));draw()});
  panel.querySelectorAll('[data-at]').forEach(b=>b.onclick=()=>goto(Number(b.dataset.at)));
  fields.forEach(f=>f.oninput=()=>{
    if(selected===2)pillarChosen=true;
    settings[proj.keys[selected]][f.dataset.field]=Number(f.value);syncSliders();draw();
  });
  $('Tick').oninput=()=>goto(Number($('Tick').value));
  $('Prev').onclick=()=>goto(seq-1);$('Next').onclick=()=>goto(seq+1);
  $('Guide').onchange=()=>{clearRuler();draw()};$('Play').onclick=play;
  $('Zero').onclick=()=>{
    const key=proj.keys[selected];settings[key]=defaultData(proj.params[key]);
    if(selected===2)pillarChosen=true;
    syncSliders();draw();
  };
  $('Default').onclick=()=>{
    const key=proj.keys[selected];
    if(selected===2)chooseAnchor('recent');
    else settings[key]=copy(selected===3?right.profiles[anchorName()||profile].right_repeater:proj.params[key]);
    syncSliders();draw();
  };
  $('Export').onclick=()=>{
    const saved=copy(settings);
    if(!enteredRR)delete saved.right_repeater;
    const data=JSON.stringify({inputs:proj.inputs,adjustments:saved,previewFrame:last},null,2);
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([data],{type:'application/json'}));
    a.download='hw4_manual_road.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
  };
  $('View').addEventListener('webglcontextlost',e=>{e.preventDefault();paused();ready=false;status('GPU 연결이 복구되면 다시 표시할게요.')});
  $('View').addEventListener('webglcontextrestored',()=>{
    try{gpu=renderer($('View'),proj);ready=true;request(seq)}catch(e){error(e)}
  });
  button.addEventListener('click',()=>open(false));
  document.getElementById('combinedRoad').addEventListener('click',()=>open(true));
  $('Combine').onclick=()=>setMode(true);
  $('Return').onclick=()=>setMode(false);
  panel.querySelectorAll('[data-part]').forEach(b=>b.onclick=()=>{part=Number(b.dataset.part);syncMode();draw();});
  $('Physical').onchange=$('Single').onchange=$('Tint').onchange=()=>{syncMode();draw();};
  function followHash(){
    if(location.hash==='#near-dash'){open(true).then(()=>goto(599));return;}
    if(location.hash==='#combined-road'){open(true);return;}
    if(location.hash==='#manual-right'&&panel.open&&ready){
      if(combined)setMode(false);
      selected=3;detail=true;startRR();syncSliders();goto(413);return;
    }
    if(['#manual-road','#manual-right'].includes(location.hash))open();
  }
  followHash();
  window.addEventListener('hashchange',followHash);
})();
