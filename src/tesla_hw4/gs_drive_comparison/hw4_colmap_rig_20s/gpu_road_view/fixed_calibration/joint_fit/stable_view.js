/* Saved causal replay. Each ID/segment owns exactly one immutable shell. */
const stableVehicleUI=(()=>{
  const by=id=>document.getElementById(id);
  const words={unknown:'판단 보류',moving:'이동',stopped:'정지'};
  const colors={moving:'#86e6d0',stopped:'#92befa',unknown:'#ccd5dc'};
  const events={predict:'예측',handoff:'카메라 전환',return:'재관측',observe:'관측'};
  let bar,labels,readout,select,current,preferred=null;
  // Replay bookmarks only. They never enter the tracker.
  const examples=[
    [37,16,'픽업'],[174,67,'왼쪽 차량'],[195,76,'필러 전환'],
    [250,117,'가림 예측'],[424,393,'전방 차량'],[492,393,'후방 연결']
  ];
  function bind(){
    bar=document.createElement('section');
    bar.id='stableReview';
    bar.hidden=true;
    bar.innerHTML=`<div class="stableExamples" id="stableExamplesOld">
      <strong>차량 추적 검토</strong>
      <button id="continuityJump" type="button" data-tick="492" data-focus="602" hidden>16.40초 · 깜빡임 전후</button>
      <button type="button" data-tick="37" data-focus="31">1.23초 · 픽업</button>
      <button type="button" data-tick="195" data-focus="233">6.50초 · 카메라 전환</button>
      <button type="button" data-tick="241" data-focus="330" data-back="1">8.03초 · 후방 진입</button>
      <button type="button" data-tick="472" data-focus="562" data-axis="1">15.73초 · 앞뒤 판별</button>
      <button type="button" data-tick="270" data-focus="359" data-back="1">9초 · 후방</button>
      <button type="button" data-tick="424" data-focus="530">14.13초 · 검은 차</button>
      <button id="stableSingle" type="button">비교 닫기</button></div>
      <div class="stableSummary">
        <label><input type="checkbox" id="stableLabels"> ID와 운동 상태</label>
        <select id="stablePick" aria-label="확인할 차량"></select>
        <output id="stableInfo"></output>
      </div><div id="stableCounts"></div>`;
    by('egoReview').append(bar);
    const bookmarks=document.createElement('div');
    bookmarks.id='identityExamples';
    bookmarks.className='stableExamples';
    bookmarks.hidden=true;
    bookmarks.innerHTML='<strong>차량 연결 확인</strong>';
    by('stableExamplesOld').after(bookmarks);
    for(const [tick,id,name] of examples){
      const b=document.createElement('button');
      b.type='button';
      b.textContent=(tick/30).toFixed(2)+'초 · '+name;
      b.onclick=()=>{
        if(locked())return;
        stop();
        alignedReview.clear();
        preferred=String(id);
        labels.checked=true;
        by('motionPredict').checked=true;
        by('fixedDiff').checked=false;
        by('motionCompare').checked=true;
        by('motionCompare').dispatchEvent(new Event('change',{bubbles:true}));
        at(playbackTime(tick));
      };
      bookmarks.append(b);
    }
    labels=by('stableLabels');select=by('stablePick');readout=by('stableInfo');
    select.onchange=()=>{
      preferred=select.value||null;
      if(preferred&&['identity','crossing','imm','world','multi','gap','kinematic','telemetry','adaptive','aligned','stationary'].includes(by('motionMode').value))labels.checked=true;
      if(by('traceSlow')?.getAttribute('aria-pressed')==='true')stop();
      alignedReview.clear();update();
    };
    labels.onchange=()=>update();
    by('stableSingle').onclick=()=>{by('motionCompare').checked=false;by('motionCompare').dispatchEvent(new Event('change'))};
    for(const b of bar.querySelectorAll('[data-tick]'))b.onclick=()=>{
      if(locked())return;
      stop();
      by('vehicles').checked=true;
      by('fixedDiff').checked=false;
      by('motionPredict').checked=true;
      viewerHome();
      if(b.dataset.back)orbitTo(0);
      if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
        by('mode').value='rightRoad';
        by('mode').dispatchEvent(new Event('change',{bubbles:true}));
      }
      preferred=b.dataset.focus;
      alignedReview.clear();
      labels.checked=true;
      const mode=by('motionMode');
      const available=value=>!!mode.querySelector('[value="'+value+'"]');
      if(b.id==='continuityJump'&&available('continuity')){
        mode.value='continuity';
      }else if(b.dataset.axis&&available('heading')){
        mode.value='heading';
        by('sourceCamera').value='left_pillar';
      }else if(mode.value!=='continuity'){
        mode.value=available('near')&&(mode.value!=='stable'||b.dataset.tick==='241')?'near':'stable';
      }
      by('motionCompare').checked=true;
      by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
      at(playbackTime(+b.dataset.tick));
    };
  }
  function prepare(db,clock,rig,source,original){
    if(!db)return null;
    if(![1,2].includes(db.schema)||db.source!==source||db.rig!==rig||db.fps!==clock.fps||
       db.frames.length!==clock.sourceSeq.length||db.seq.length!==db.frames.length||
       db.seq.some((s,k)=>s!==clock.sourceSeq[k]))throw Error('새 차량 기록의 카메라·시각 확인 필요');
    const recent=new Map();
    if(db.schema===2&&db.surfaces?.length!==db.frames.length)throw Error('차량 사진 시각 불일치');
    const result=db.frames.map((records,k)=>{
      if(db.schema===2&&db.surfaces[k]?.length!==records.length)throw Error('차량 사진 수 불일치');
      const ids=new Set();
      return records.map((row,j)=>{
        const [id,segment,x,y,yaw,a,b,theta,vx,vy,rx,ry,coast,status,event,last,gain]=row;
        const key=id+'/'+segment;
        const sourceBody=db.bodies[key];
        const patch=db.surfaces?.[k]?.[j];
        let photo=null;
        if(patch){
          if(coast)throw Error('예측 차량에 새 사진이 들어왔습니다.');
          const src=patch.ref===undefined?patch:original[k].find(a=>a.id===patch.ref)?.body?.photo;
          if(!src?.rgba||src.size[0]!==patch.size[0]||src.size[1]!==patch.size[1]||
             ![...patch.eye,...patch.axes,...patch.lens,...patch.affine,...patch.rect].every(Number.isFinite))
            throw Error('차량 사진과 투영 자료가 일치하지 않습니다.');
          photo={...patch,rgba:src.rgba};
          recent.set(key,{photo,seq:db.seq[k]});
        }else if(coast){
          const held=recent.get(key);
          if(held?.seq===last)photo=held.photo;
        }else recent.delete(key);
        const body=sourceBody&&{...sourceBody,shape:sourceBody.shape==='round'?null:sourceBody.shape,photo};
        if(ids.has(id)||!body||body.lock>db.seq[k]||last>db.seq[k]||!words[status]||
           !events[event]||!row.slice(2,12).every(Number.isFinite)||!body.size.every(v=>v>0))
          throw Error('차량 ID와 치수 확인 필요');
        ids.add(id);
        return {id,segment,body,cls:body.cls,dims:body.size,pose:[x,y,yaw],evidence:row[17],age:db.seq[k]-last,
                capturePose:hw4RegisterCapture([a,b,theta],k,clock),speed:Math.hypot(vx,vy),
                relative:[rx,ry],predicted:Boolean(coast),status,event,gain,last,stable:true};
      });
    });
    if(!bar)bind();
    return result;
  }
  function sync(active,compare){
    if(!bar)return;
    bar.hidden=!active;
    by('egoExamples').hidden=active;
    by('stableSingle').hidden=!compare;
    alignedReview.sync(by('motionMode').value);
    const identity=by('motionMode').value==='identity';
    by('identityExamples').hidden=!identity;
    if(identity)by('stableExamplesOld').hidden=true;

    if(!active){current=null;preferred=null;}
  }
  function describe(objects,k){
    if(!bar||bar.hidden)return;
    const all=objects.slice().sort((a,b)=>Math.hypot(...a.pose.slice(0,2))-Math.hypot(...b.pose.slice(0,2)));
    const key=by('motionMode').value+'/'+all.map(o=>o.id).join('-');
    if(current!==key){
      const empty=new Option('가까운 차부터','');
      const opts=all.map(o=>new Option('#'+o.id+'  ·  '+({cargo:'탑차',pickup:'픽업'}[o.body.shape]||({2:'승용·SUV',3:'이륜차',5:'버스',7:'트럭'}[o.cls]||'차량')),o.id));
      select.replaceChildren(empty,...opts);
      current=key;
    }
    const focus=preferred?all.find(o=>String(o.id)===preferred):all[0];
    alignedReview.describe(k,preferred);
    pathReview.describe(k,focus,preferred);
    if(preferred&&!focus){
      if(![...select.options].some(o=>o.value===preferred))select.add(new Option('#'+preferred+'  ·  현재 없음',preferred));
    }
    select.value=preferred||'';
    const counts={moving:0,stopped:0,unknown:0};
    for(const o of all)counts[o.status]++;
    if(focus){
      const dim=focus.body.size.map(v=>v.toFixed(2)).join(' × ');
      const speed=focus.offlineAnchor?'정지 가설':focus.status==='unknown'?'속도 판단 중':(focus.speed*3.6).toFixed(1)+' km/h';
      const source=['multi','world','imm','crossing'].includes(by('motionMode').value)?multiMatch.evidence(k,focus):events[focus.event];
      readout.textContent='#'+focus.id+'  ·  '+words[focus.status]+'  ·  '+source+'  ·  '+speed+'  ·  '+dim+' m';
      const style=by('simpleBodies').checked?'단순 차체':focus.body.photo?(focus.predicted?'직전 사진':'관측 사진'):'사진 없음 · 기본 재질';
      readout.textContent+='  ·  '+style;
      readout.title='도로 기준 속도 추정치와 고정한 차체의 폭, 길이, 높이';
    }else readout.textContent=preferred?'이 시각에는 선택한 차량이 표시되지 않아요.':'이 시각에는 표시할 차량이 없어요.';
    by('stableCounts').textContent='6개 카메라 합계  ·  이동 '+counts.moving+'  /  정지 '+counts.stopped+'  /  판단 보류 '+counts.unknown+
        '  ·  예측 포함 '+objects.filter(x=>x.predicted).length+'대  ·  정지는 주차 여부와 구분합니다.';
    return focus;
  }
  function draw(c,k,index,offset,objects){
    const target=['identity','world','imm','crossing'].includes(by('motionMode').value)?preferred:preferred&&!offset&&by('motionMode').value==='multi'?
      String(multiMatch.original(k,Number(preferred))?.id??''):alignedReview.sourceId(preferred,offset);
    const focus=!offset&&by('motionCompare').checked?
      (target?objects.find(o=>String(o.id)===target):null):describe(objects,k);
    if(!labels?.checked||!objects.length||bar.hidden||pathReview.magnified())return;
    if(preferred&&by('motionCompare').checked&&by('motionMode').value==='adaptive')return;
    const used=[];
    overlay.save();
    overlay.font='bold 12px "Malgun Gothic", sans-serif';
    overlay.textAlign='left';overlay.textBaseline='alphabetic';
    const candidates=preferred&&pathReview.owns(by('motionMode').value)?objects.filter(o=>o===focus):objects;
    const sorted=[...candidates].sort((a,b)=>Number(b===focus)-Number(a===focus)||
      Number(!!b.bridged)-Number(!!a.bridged)||a.id-b.id);
    for(const o of sorted){
      const p=world(o.pose[0],o.pose[1],o.body.size[2],index).map((v,i)=>v-c.eye[i]);
      const depth=dot(p,c.f);
      if(depth<=.5)continue;
      const x=W/2+F*dot(p,c.r)/depth, y=H/2-F*dot(p,c.u)/depth;
      if(x<0||x>=W||y<0||y>=H)continue;
      if(by('motionMode').value==='heading'&&o===focus){
        // Project the positive longitudinal axis in the current camera.
        // This is the nose direction, including for stationary vehicles.
        const yaw=o.pose[2],length=o.body.size[1];
        const q=world(o.pose[0]+Math.sin(yaw)*length*.42,
          o.pose[1]+Math.cos(yaw)*length*.42,o.body.size[2],index).map((v,i)=>v-c.eye[i]);
        const z=dot(q,c.f);
        if(z>.5){
          const dx=W/2+F*dot(q,c.r)/z-x,dy=H/2-F*dot(q,c.u)/z-y;
          const d=Math.hypot(dx,dy);
          if(d>2){
            const L=Math.min(70,Math.max(23,d));
            overlay.save();
            overlay.translate(offset+x,y+7);
            overlay.rotate(Math.atan2(dy,dx));
            overlay.lineCap='round';overlay.lineJoin='round';
            overlay.beginPath();
            overlay.moveTo(-L*.4,0);overlay.lineTo(L*.6,0);
            overlay.moveTo(L*.6-8,-5);overlay.lineTo(L*.6,0);overlay.lineTo(L*.6-8,5);
            overlay.lineWidth=5;overlay.strokeStyle='#071519';overlay.stroke();
            overlay.lineWidth=2.5;overlay.strokeStyle=offset||!by('motionCompare').checked?'#84f6d8':'#ffcd75';
            overlay.stroke();overlay.restore();
          }
        }
      }
      const picked=preferred&&o===focus&&['multi','world','imm','crossing'].includes(by('motionMode').value);
      const detail=picked&&!by('motionCompare').checked&&!o.predicted?multiMatch.evidence(k,o):(o.predicted?'예측':'관측');
      const txt='#'+o.id+' '+(picked?words[o.status]+' · '+detail:o.predicted?'예측':o.offlineAnchor?'정지 가설':words[o.status]);
      const width=Math.ceil(overlay.measureText(txt).width)+14;
      const left=Math.round(Math.max(1,Math.min(W-width-1,x-width/2))),top=Math.max(1,Math.round(y-24));
      if(used.some(([a,b,w])=>Math.abs(top-b)<21&&left<a+w+3&&a<left+width+3))continue;
      used.push([left,top,width]);
      overlay.fillStyle='#071519e8';overlay.fillRect(offset+left,top,width,20);
      overlay.fillStyle=o.predicted?'#ffca80':colors[o.status];
      overlay.fillText(txt,offset+left+7,top+14);
      if(o===focus)overlay.fillRect(offset+left,top+18,width,2);
    }
    overlay.restore();
  }
  function focusNearest(){preferred=null;current=null;alignedReview.clear();}
  function focus(id){preferred=String(id);current=null;}
  return {prepare,sync,draw,focusNearest,focus};
})();
