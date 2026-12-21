/* Keep the original controls as the source of truth. Registered listeners,
   keyboard shortcuts, query flags and preset diagnostics use the same nodes. */
(() => {
  const by=id=>document.getElementById(id);
  const root=document.querySelector('main');
  const svg=path=>'<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+path+'"/></svg>';
  const head=document.createElement('header');
  head.className='v-head';
  head.innerHTML=`
    <span class="v-brand">${svg("M12 3 2 8l10 5 10-5-10-5ZM2 12l10 5 10-5M2 16l10 5 10-5")}</span>
    <h1>HW4 <span>리얼리티 뷰</span></h1>
    <div class="v-meta">카메라 6대 <i></i> 640 × 360 <span id="vCadence" title="재생 중 최근 1초간 뷰어가 갱신한 서로 다른 프레임 수"></span></div>
    <div id="vOpen"></div>`;
  const main=document.createElement('section');
  main.className='v-grid';
  main.innerHTML=`
   <section class="v-main">
     <div class="v-camera"><div id="vViews" role="group" aria-label="시점 선택"></div><div id="vOrbit"></div></div>
     <div id="vStage"></div>
     <div id="vTransport"><div id="vStepper"><button id="vPrev" aria-label="이전 프레임" title="이전 프레임">${svg('M5 5v14M19 5l-11 7 11 7Z')}</button>
       <button id="vNext" aria-label="다음 프레임" title="다음 프레임">${svg('M19 5v14M5 5l11 7-11 7Z')}</button></div>
       <div class="v-clock"><span id="vClock"></span><span> / 20.00초</span></div>
       <select id="vJumps" aria-label="장면 이동" title="장면 이동"><option value="">장면 이동</option></select>
     </div>
     <div id="vNotes"></div>
   </section>
   <aside class="v-side">
     <h2>${svg('M3 6h4m4 0h10M7 4h4v4H7zM3 17h10m4 0h4M13 15h4v4h-4z')} 보기 설정</h2>
     <fieldset id="vVehicles"><legend>차량</legend></fieldset>
     <fieldset id="vLayers"><legend>배경</legend>
       <label><input type="checkbox" id="vPhoto">사진 노면</label>
     </fieldset>
     <details id="vTrackOptions"><summary>차량 추적과 외형</summary><div id="vTrackSettings"></div></details>
     <details id="vSceneOptions"><summary>노면과 배경 설정</summary>
      <fieldset id="vSteps"><legend>노면 단계</legend>
       <div id="vSelect"></div>
       <div class="v-nav"><button id="vBack" type="button">‹ 이전</button><span id="vOrder" aria-live="polite"></span><button id="vForward" type="button">다음 ›</button></div>
       <span id="vModel"></span>
      </fieldset>
      <div id="vBackground"></div>
     </details>
     <details id="vMore"><summary>실험과 비교</summary>
       <fieldset id="vInspect"><legend>비교 도구</legend></fieldset>
       <div id="vExtras"></div>
     </details>
   </aside>`;
  const mount=(id,...nodes)=>by(id).append(...nodes);
  const rename=(id,s)=>{const b=by(id); b.textContent=s;return b};
  const row=(id,s,title,where)=>{
    const box=by(id);
    if(!box)return;
    const label=box.closest('label');
    if(!label)return;
    if(s)label.replaceChildren(box,document.createTextNode(s));
    if(title)label.title=title;
    mount(where,label);
  };
  root.prepend(head,main);
  mount('vOpen',by('combinedRoad'));
  mount('vStage',by('sourceWrap'));
  const loader=document.createElement('div');
  loader.className='v-loading';
  loader.textContent='6개 카메라와 3D 장면을 불러오는 중';
  by('stage').append(loader);
  mount('vOrbit',rename('home','시점 복귀'),rename('reverse','180° 회전'));
  by('home').insertAdjacentHTML('afterbegin',svg('M3 4v6h6M3 10a9 9 0 1 1 1.8 8'));
  by('vTransport').prepend(by('play'));
  by('vStepper').after(by('time'));
  mount('vClock',by('stamp'));
  const seek=k=>{
    const bar=by('time');
    if(bar.disabled)return;
    bar.value=Math.max(0,Math.min(Number(bar.max),k));
    bar.dispatchEvent(new Event('input',{bubbles:true}));
  };
  by('vPrev').onclick=()=>seek(Number(by('time').value)-1);
  by('vNext').onclick=()=>seek(Number(by('time').value)+1);
  for(const [k,name] of [[0,'처음'],[37,'픽업 전환'],[112,'노란선'],[195,'검은 차'],[270,'야자수'],[298,'줄기 비교'],[340,'중앙분리대'],[413,'점선'],[599,'마지막']]){
    by('vJumps').add(new Option((k/30).toFixed(2)+'초 · '+name,String(k)));
  }
  by('vJumps').onchange=event=>{
    const menu=event.target;
    if(menu.value!=='')seek(Number(menu.value));
    menu.value='';
  };
  mount('vNotes',by('state'));
  row('jointRefined','공동 3DGS 개선본','같은 시점에서 배경을 교체합니다. 끄면 기존 공동 학습 결과를 봅니다.','vBackground');
  row('boundaryFit','지면·지상 경계 공동 최적화','끄면 직전 지상 개선본으로 돌아갑니다. 멀리 있는 잔디는 깊이 오차가 커질 수 있습니다.','vBackground');
  row('rangeVerge','원거리 잔디 완화 · 실험','모델 3에서 추가한 잔디 표본만 자차 기준 12~16m에 걸쳐 줄입니다. 먼 곳에 빈틈이 늘 수 있습니다.','vBackground');
  mount('vNotes',by('jointNotice'),by('egoReview'),by('vehicleTrace'));
  const telemetry=document.createElement('details');
  telemetry.id='vTelemetry';
  telemetry.innerHTML='<summary>자차 주행 정보</summary>';
  by('egoValues').before(telemetry);
  telemetry.append(by('egoValues'));
  row('showSky','관측된 하늘','','vLayers');
  row('currentRaw','원거리 카메라 영상','멀리 있는 배경을 원본 영상으로 보완합니다.','vBackground');
  row('vehicles','주변 차량 표시','저장된 궤적에 따라 주변 차량을 표시합니다.','vVehicles');
  mount('vVehicles',by('motionBox'));
  // Reuse the live controls. The playback, query links and review presets
  // refer to these exact elements, including when the panel is collapsed.
  mount('vTrackSettings',by('motionMode'),by('motionHint'),by('motionCompare').closest('label'));
  row('simpleBodies','단순 3D 차체','체크를 풀면 원본 카메라에서 관측한 사진을 사용합니다. 차량 궤적과 크기는 그대로입니다.','vTrackSettings');
  mount('vTrackSettings',by('photoStyle'),by('photoTruck'));
  row('egoShadow','자차 그림자','','vTrackSettings');
  row('fixedDiff',null,'같은 시각과 같은 시점의 두 장면을 비교합니다.','vInspect');
  row('registration','차선 시간 정합','','vExtras');
  row('frontLock','전방 노면 고정','','vExtras');
  row('markOwner','교차로 연결 도색','','vExtras');
  row('localRoad','국소 노면 높이 보정','','vExtras');
  row('handoffOn','차량 궤적 연결','카메라 전환 중 끊기는 구간을 이어 줍니다.','vExtras');
  row('frontBg','카메라 원본 배경','','vExtras');
  mount('vExtras',by('estimatorControl'),by('manualRoad'),by('liveStats'));
  const camera=by('sourceCamera');
  const modeBox=by('mode');
  const diff=by('fixedDiff');
  const fire=box=>box.dispatchEvent(new Event('change',{bubbles:true}));
  const photo=by('vPhoto');
  const steps=[
    ['gs','3DGS · 사진 노면 끔'],['smooth','기본 사진 노면'],['surfaceRoad','높이·기울기 보정'],
    ['laneRoad','근거리 차선 고정'],['laneFusion','차선별 사진 보완'],['rightRoad','오른쪽 차선 정합']
  ];
  const pairs=[
    ['sceneAB','3DGS와 사진 노면'],['localRoadAB','국소 높이 보정 전후'],
    ['laneAB','차선 정합 전후'],['handoffAB','차량 궤적 연결 전후']
  ];
  const selected=modeBox.value;
  for(const [name,entries] of [['단계별 보기',steps],['두 화면 비교',pairs]]){
    const group=document.createElement('optgroup');
    group.label=name;
    modeBox.append(group);
    for(const [value,text] of entries){
      const opt=modeBox.querySelector('option[value="'+value+'"]');
      opt.title=opt.textContent;
      opt.textContent=text;
      group.append(opt);
    }
  }
  modeBox.value=selected;
  modeBox.setAttribute('aria-label','단계별 보기와 두 화면 비교');
  mount('vSelect',modeBox,by('laneReference').closest('label'));
  const stepKeys=steps.map(([key])=>key);
  const stepTo=dir=>{
    const i=stepKeys.indexOf(modeBox.value);
    const value=i<0?activePhoto:stepKeys[i+dir];
    if(!value)return;
    modeBox.value=value;
    fire(modeBox);
  };
  by('vBack').onclick=()=>stepTo(-1);
  by('vForward').onclick=()=>stepTo(1);
  for(const choice of camera.options){
    const b=document.createElement('button');
    b.textContent=choice.textContent;b.dataset.camera=choice.value;
    b.onclick=()=>{
      if(choice.value==='chase'){by('home').click();sync();return;}
      camera.value=choice.value;
      fire(camera);sync();
    };
    mount('vViews',b);
  }
  let activePhoto='rightRoad';
  photo.onchange=()=>{
    if(!photo.checked&&diff?.checked)diff.checked=false;
    modeBox.value=photo.checked?activePhoto:'gs';
    fire(modeBox);sync();
  };
  const controls=by('vViews').querySelectorAll('button');
  function sync(){
    const chase=camera.value==='chase';
    const step=stepKeys.indexOf(modeBox.value);
    if(step>0)activePhoto=modeBox.value;
    by('vOrder').textContent=step<0?'비교 중':(step+1)+' / '+steps.length;
    by('vBack').textContent=step<0?'‹ 한 화면':'‹ 이전';
    by('vBack').disabled=modeBox.disabled||step===0;
    by('vForward').disabled=modeBox.disabled||step<0||step===steps.length-1;
    by('laneReference').closest('label').hidden=modeBox.value!=='laneAB';
    by('vModel').textContent=by('boundaryFit').checked?(by('rangeVerge').checked&&!by('rangeVerge').disabled?'모델 3 · 원거리 잔디 완화':'모델 3 · 지면과 지상 공동 최적화'):by('jointRefined').checked?'모델 2 · 지상 개선본':'모델 1 · 기존 공동 학습본';
    const checked=modeBox.value!=='gs'&&!(!by('jointGs').parentElement.hidden&&by('jointGs').checked);
    photo.checked=checked;
    if(diff){
      const available=checked&&['rightRoad','smooth'].includes(modeBox.value);
      if(!available)diff.checked=false;
      diff.disabled=!available;
    }
    for(const b of controls)b.setAttribute('aria-pressed',String(camera.value===b.dataset.camera));
    by('vOrbit').hidden=!chase;
    by('vStage').title=chase?'드래그로 회전  ·  우클릭 드래그로 이동  ·  휠로 확대':'렌즈 왜곡을 보정한 원본과 같은 시각·화각의 가상 화면입니다. 카메라별 기록 번호는 다를 수 있습니다.';
    by('vInspect').hidden=!by('vInspect').querySelector('label:not([hidden]),button:not([hidden])');
    by('vPrev').disabled=by('vNext').disabled=by('time').disabled;
    by('vJumps').disabled=by('time').disabled;
  }
  const syncTime=()=>{
    const f=Number(by('time').value);
    by('time').style.setProperty('--pos',f/599*100+'%');
    by('time').setAttribute('aria-valuetext',by('stamp').textContent);
  };
  const cadence=by('vCadence');
  let playingNow=false, since=0, rendered='', count=0;
  const syncPlay=()=>{
    const button=by('play');
    button.dataset.playing=String(button.textContent!=='재생');
    const next=button.textContent==='일시정지';
    if(playingNow===next)return;
    playingNow=next;
    count=0;since=performance.now();
    rendered=document.body.dataset.rendered;
    cadence.textContent=next?'갱신률 측정 중':'';
  };
  new MutationObserver(()=>{
    if(!playingNow||document.body.dataset.rendered===rendered)return;
    rendered=document.body.dataset.rendered;
    const now=performance.now();
    count++;
    if(now-since<1000)return;
    cadence.textContent='갱신 '+(1000*count/(now-since)).toFixed(1)+' fps';
    count=0;since=now;
  }).observe(document.body,{attributes:true,attributeFilter:['data-rendered']});
  new MutationObserver(sync).observe(by('rangeVerge'),{attributes:true,attributeFilter:['disabled']});
  new MutationObserver(sync).observe(by('boundaryFit'),{attributes:true,attributeFilter:['disabled']});
  new MutationObserver(sync).observe(by('jointRefined'),{attributes:true,attributeFilter:['disabled']});
  new MutationObserver(syncTime).observe(by('stamp'),{childList:true});
  new MutationObserver(syncPlay).observe(by('play'),{childList:true});
  new MutationObserver(()=>{loader.hidden=by('state').textContent.includes('Chrome')}).observe(by('state'),{childList:true});
  new MutationObserver(sync).observe(by('time'),{attributes:true,attributeFilter:['disabled']});
  if(by('fixedDiff'))new MutationObserver(sync).observe(by('fixedDiff').closest('label'),{attributes:true,attributeFilter:['hidden']});
  root.addEventListener('change',sync);
  for(const id of ['home','reverse','laneCompare','jointJump','rightMarkJump'])by(id).addEventListener('click',sync);
  sync();syncTime();syncPlay();
  root.classList.add('viewer');
})();
