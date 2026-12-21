/* Paired causal replays. Only the local review controls know these bookmarks. */
const pathReview=(()=>{
  const by=id=>document.getElementById(id);
  const owns=choice=>choice==='kinematic'||choice==='gap';
  const modes=choice=>choice==='gap'?['kinematic','gap']:['telemetry','kinematic'];
  const examples=[
    ['start','처음부터',0],
    ['parking','오른쪽 주차열',72,54,-2.35,.32,17],
    ['passing','왼쪽 통행 차량',195,76,2.06,.34,18],
    ['handover','카메라 전환',229,196,1.57,.45,19],
    ['gap','16.40초',492,459,2.43,.35,18]
  ];
  let toolbar, details, frames, poses, zoom, focusId, frameKey, layers, isGap;
  let baselineReasons, gapCases;
  const gapFocus=['review','5.80초 · 왼쪽',174,76];
  const reasonText={occupied:'차체 겹침',conflict:'검출 충돌',uncertain:'위치 불확실',
                    existence:'존재 근거 부족',unconfirmed:'관측 부족'};
  const idKey=row=>row[0]+'/'+row[1];

  // The gap experiment can add or suppress predicted rows. Source photos
  // belong to measured identities, never to the array index after filtering.
  function prepareGap(run,db,edited,clock,rig,hash,raw){
    const n=db.seq.length;
    if(run.rig!==rig||run.seq?.length!==n||run.frames?.length!==n||
       run.seq.some((s,k)=>s!==db.seq[k]))throw Error('깜빡임 비교 시각이나 캘리가 달라요.');
    const last=new Map();
    const surfaces=run.frames.map((rows,k)=>{
      const observed=new Map();
      db.fit.frames[k].forEach((r,j)=>{if(!r[12])observed.set(idKey(r),j);});
      const patches=rows.map(row=>{
        const key=idKey(row);
        if(row[12]){
          if(row[15]!==last.get(key)||row[15]>=run.seq[k])throw Error('차량 예측의 최근 관측이 달라요.');
          return null;
        }
        const j=observed.get(key);
        const base=db.fit.frames[k][j];
        if(!base||base.length!==row.length||base.some((v,i)=>v!==row[i]))
          throw Error('깜빡임 비교의 직접 관측이 달라요.');
        observed.delete(key);
        last.set(key,row[15]);
        return edited[k][j];
      });
      if(observed.size)throw Error('깜빡임 비교의 직접 관측이 빠졌어요.');
      return patches;
    });
    return stableVehicleUI.prepare({...db,frames:run.frames,surfaces},clock,rig,hash,raw);
  }

  // Review links only. These use the difference at the selected time,
  // independent of which IDs appear later in either recording.
  function differences(before,after){
    const cases=[];
    let prior=new Set();
    for(let k=0;k<before.length;k++){
      const changes=new Set();
      for(const [source,other,added] of [[after,before,true],[before,after,false]]){
        const present=new Set(other[k].map(idKey));
        for(const r of source[k]){
          const key=idKey(r);
          if(present.has(key))continue;
          changes.add(key);
          if(prior.has(key))continue;
          const reason=baselineReasons[k].get(key);
          const label=added?(reasonText[reason]||'예측 연결'):'예측 제외';
          cases.push(['change',(k/30).toFixed(2)+'초 · #'+r[0]+' · '+label,k,r[0]]);
        }
      }
      prior=changes;
    }
    return cases;
  }
  function prepare(db,clock,rig,hash,raw,target){
    const {fit,odometry,frames:before}=db;
    if(!db.telemetry_pose||db.origin!=='first-exposure'||db.stationary||
       [fit.frames,fit.corrections,odometry].some(arr=>arr.length!==clock.sourceSeq.length)||
       odometry.some(p=>p.length!==3||!p.every(Number.isFinite)))
      throw Error('자차 위치와 차량 자료의 시각이 달라요.');
    alignedReview.checkMotionPair(db,clock);
    const edited=fit.frames.map((group,k)=>{
      const delta=fit.corrections[k];
      if(before[k].length!==group.length)throw Error('비교 차량 수가 달라요.');
      return group.map((row,j)=>{
        const old=before[k][j];
        if(row.length!==old.length||row.some((v,i)=>(i<2||i===12||i>13)&&old[i]!==v))
          throw Error('차량 ID나 관측 근거가 달라요.');
        const patch=db.surfaces[k][j];
        if(!Object.hasOwn(delta,j))return patch;
        if(!patch||row[12]||'rgba' in delta[j]||'ref' in delta[j])
          throw Error('비교 차량의 사진이 달라요.');
        return {...patch,...delta[j]};
      });
    });
    const telemetry=stableVehicleUI.prepare(db,clock,rig,hash,raw);
    const kinematic=stableVehicleUI.prepare({...db,frames:fit.frames,surfaces:edited},clock,rig,hash,raw);
    Object.assign(target,{telemetry,kinematic});
    if(window.hw4GapReview){
      try{
        const gap=prepareGap(window.hw4GapReview,db,edited,clock,rig,hash,raw);
        baselineReasons=db.hold.decisions.map(group=>new Map(group.map(r=>[idKey(r),r[7]])));
        gapCases=differences(fit.frames,window.hw4GapReview.frames);
        target.gap=gap;
      }catch(error){
        console.error('깜빡임 비교 자료를 확인하세요.',error);
        by('motionBox').insertAdjacentText('afterbegin','차량 표시 자료 불일치 · 기존 운동 상태 보정으로 열었어요.');
      }
    }
    poses=odometry;layers=target;
    frames=[telemetry,kinematic];
    bind();
  }

  function jump(sample,kind='kinematic'){
    if(locked())return;
    stop();
    viewerHome();
    const [key,,tick,id,yaw,pitch,dist]=sample;
    by('vehicles').checked=true;
    by('fixedDiff').checked=false;
    by('motionMode').value=kind;
    by('motionPredict').checked=true;
    by('motionCompare').checked=true;
    by('stableLabels').checked=!!id;
    by('pathMagnify').checked=!!id;
    stableVehicleUI.focusNearest();
    if(id)stableVehicleUI.focus(id);
    if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
      by('mode').value='rightRoad';
      by('mode').dispatchEvent(new Event('change',{bubbles:true}));
    }
    if(yaw!==undefined)orbitTo(yaw,pitch,dist);
    by('sourceCamera').value='chase';
    by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
    if(kind==='gap'){
      const chosen=gapCases.findIndex(e=>e[2]===tick&&e[3]===id);
      by('gap_cases').value=chosen<0?'':String(chosen);
    }
    at(playbackTime(tick));
    if(key==='start')startPlayback();
  }

  // Test the selected panel's camera ray against the rendered vehicles.
  // Do this only on a tap. Rendering and dragging do no per-vehicle hit work.
  let lastPair=null;
  function pickCar(event){
    if(!lastPair||locked()||toolbar.hidden||!by('motionCompare').checked||view.width!==2*W)return;
    const {c,index,k}=lastPair, rect=view.getBoundingClientRect();
    const x=(event.clientX-rect.left)*view.width/rect.width;
    const y=(event.clientY-rect.top)*H/rect.height;
    if(x<0||y<0||x>=2*W||y>=H)return;
    const side=Number(x>=W);
    const ray=c.f.map((f,i)=>f+((x-side*W-W/2)*c.r[i]+(H/2-y)*c.u[i])/F);
    const sceneYaw=poseAt(index)[2], source=hasSourceCamera();
    let best=Infinity, hit=null;
    for(const car of frames[side][k]){
      if(car.predicted&&!by('motionPredict').checked)continue;
      const p=source?car.capturePose:car.pose, size=car.body.size;
      const centre=world(p[0],p[1],size[2]/2,index);
      const delta=centre.map((a,i)=>a-c.eye[i]);
      const yaw=p[2]+sceneYaw, cs=Math.cos(yaw), sn=Math.sin(yaw);
      const axes=[[cs,-sn,0],[sn,cs,0],[0,0,1]];
      let near=.5, far=Infinity;
      for(let i=0;i<3;i++){
        const d=dot(delta,axes[i]), v=dot(ray,axes[i]), h=size[i]/2;
        if(Math.abs(v)<1e-8){
          if(Math.abs(d)>h){far=-1;break;}
          continue;
        }
        const a=(d-h)/v,b=(d+h)/v;
        near=Math.max(near,Math.min(a,b));
        far=Math.min(far,Math.max(a,b));
        if(near>far)break;
      }
      if(near<=far&&near<best){best=near;hit=car;}
    }
    if(!hit)return;
    stop();
    stableVehicleUI.focus(hit.id);
    by('stableLabels').checked=true;
    by('pathMagnify').checked=true;
    at(playbackTime(k));
  }
  function bindPicking(){
    let down=null;
    view.addEventListener('pointerdown',e=>{
      down=e.isPrimary&&e.button===0&&!e.shiftKey&&lastPair?
        {id:e.pointerId,x:e.clientX,y:e.clientY}:null;
    });
    const moved=e=>!down||e.pointerId!==down.id||Math.hypot(e.clientX-down.x,e.clientY-down.y)>4;
    view.addEventListener('pointermove',e=>{if(moved(e))down=null;});
    view.addEventListener('pointercancel',()=>{down=null;});
    view.addEventListener('pointerup',e=>{
      const tap=!moved(e);down=null;
      if(tap)pickCar(e);
    });
  }

  function bindGaps(){
    const entry=document.createElement('button');
    entry.id='path_gaps';entry.type='button';
    entry.textContent='깜빡임 전후';
    entry.title='5.80초의 왼쪽 차량과 전체 20초의 표시 차이를 같은 시점에서 비교';
    entry.onclick=()=>jump(gapFocus,'gap');
    by('vOpen').prepend(entry);
    const controls=document.createElement('span');
    controls.id='gapTools';
    controls.innerHTML='<strong>깜빡임 전후</strong>'+
      '<button type="button" id="gap_start">20초 전체 재생</button>'+
      '<button type="button" id="gap_focus">5.80초 · 왼쪽</button>'+
      '<select id="gap_cases" aria-label="차량 표시 차이가 시작되는 시각"></select>';
    toolbar.append(controls);
    controls.querySelector('#gap_start').onclick=()=>jump(examples[0],'gap');
    controls.querySelector('#gap_focus').onclick=()=>jump(gapFocus,'gap');
    const menu=controls.querySelector('#gap_cases');
    // Bookmarks never alter the trajectory or invent a comparison.
    for(const [name,label,tick,id] of [['overlap','6.20초 · 차체 겹침',186,107],['conflict','9.47초 · 검출 충돌',284,242]]){
      const sample=gapCases.find(s=>s[2]===tick&&s[3]===id);
      if(!sample)continue;
      const btn=document.createElement('button');
      btn.id='gap_'+name;
      btn.type='button';
      btn.textContent=label;
      btn.title=sample[1];
      btn.onclick=()=>jump(sample,'gap');
      menu.before(btn);
    }
    menu.title='6개 카메라 전체 기준입니다. 후방 상공뷰 밖에 있는 차량도 포함합니다.';
    menu.add(new Option('표시가 달라진 구간 · '+gapCases.length+'건',''));
    gapCases.forEach((s,i)=>menu.add(new Option(s[1],String(i))));
    menu.disabled=gapCases.length===0;
    menu.onchange=()=>{if(menu.value!=='')jump(gapCases[Number(menu.value)],'gap');};
  }
  function bind(){
    toolbar=document.createElement('div');
    toolbar.id='pathExamples';
    toolbar.setAttribute('role','group');
    toolbar.setAttribute('aria-label','차량 전후 비교');
    const motionTools=document.createElement('span');
    motionTools.id='pathMotion';
    motionTools.innerHTML='<strong>차량 운동 전후</strong>';
    toolbar.append(motionTools);
    for(const item of examples){
      const button=document.createElement('button');
      button.id='path_'+item[0];
      button.type='button';
      button.textContent=item[1];
      button.title=item[2]?(item[2]/30).toFixed(2)+'초 · #'+item[3]:'보정 전후를 같은 시점에서 20초 동안 재생';
      button.onclick=()=>jump(item);
      motionTools.append(button);
    }
    if(layers.gap)bindGaps();
    const tools=document.createElement('label');
    tools.innerHTML='<input type="checkbox" id="pathMagnify">선택 차량 확대';
    const loop=document.createElement('button');
    loop.type='button';
    loop.id='pathSlow';
    loop.setAttribute('aria-pressed','false');
    loop.textContent='¼배속 반복';
    loop.onclick=()=>alignedReview.toggleLoop(true);
    const pick=document.createElement('small');
    pick.id='pathPickHint';
    pick.textContent='화면 속 차량을 클릭해 확대';
    toolbar.append(tools,loop,pick);
    bindPicking();
    tools.querySelector('input').onchange=()=>{
      if(by('pathMagnify').checked){
        by('stableLabels').checked=true;
        if(!by('motionCompare').checked)by('motionCompare').click();
      }
      update();
    };
    const close=document.createElement('button');
    close.id='pathClose';
    close.type='button';
    close.textContent='보정 후만 보기';
    close.onclick=()=>{
      by('motionCompare').checked=false;
      by('motionCompare').dispatchEvent(new Event('change',{bubbles:true}));
    };
    toolbar.append(close);
    details=document.createElement('section');
    details.id='pathReading';
    details.hidden=true;
    details.setAttribute('aria-label','선택 차량의 최근 0.2초 비교');
    details.innerHTML='<strong id="pathID"></strong><div><span>도로 기준 이동</span><output id="pathStep"></output></div>'+
      '<div><span>좌우 흔들림</span><output id="pathBend"></output></div>'+
      '<small>직전 0.2초 · 이동은 정지 차에서, 좌우 흔들림은 직진 차에서 확인하세요.</small>';
    const caution=document.createElement('span');
    caution.id='pathExceptions';
    caution.append('남은 오차');
    for(const sample of [['drift','주차 밀림',369,371,-.80,.32,18],
                         ['entry','진입 흔들림',510,463,2.44,.33,18]]){
      const go=document.createElement('button');
      go.id='path_'+sample[0];
      go.type='button';
      go.textContent=sample[1];
      go.title=(sample[2]/30).toFixed(2)+'초 · #'+sample[3]+' · 보정 뒤 오차가 커진 예시';
      go.onclick=()=>jump(sample);
      caution.append(go);
    }
    details.append(caution);
    const evidence=document.createElement('div');
    evidence.id='gapReading';
    evidence.hidden=true;
    evidence.innerHTML='<span>현재 표시</span><output id="gapPresence"></output>'+
      '<span>최근 7프레임</span><output id="gapCount"></output>';
    details.append(evidence);
    details.title='이동은 자차 운동을 뺀 양 끝 위치의 거리입니다. 좌우 흔들림은 두 위치의 중점에서 중간 시각의 차량이 옆으로 벗어난 거리입니다. 실제 위치 오차를 뜻하지 않습니다.';
    details.dataset.motionTitle=details.title;
    const host=by('vTransport')||by('time').parentElement;
    zoom=document.createElement('canvas');
    zoom.id='pathZoom';
    zoom.width=W*2;zoom.height=188;
    zoom.title='양쪽을 같은 배율로 확대합니다. 아래 삼각형은 추정한 차체 바닥 중심입니다. 오른쪽 눈금은 자차 운동을 뺀 직전 0.6초 궤적입니다. 한 칸은 2m이며, 위쪽이 자차 전방입니다.';
    zoom.hidden=true;
    host.after(toolbar,zoom,details);
  }
  function sync(kind,active,paired){
    if(!toolbar?.isConnected)return;
    isGap=kind==='gap';
    if(owns(kind))frames=modes(kind).map(name=>layers[name]);
    toolbar.hidden=!active||!owns(kind);
    const reviewing=isGap&&paired&&!toolbar.hidden;
    if(layers.gap){
      by('path_gaps').setAttribute('aria-pressed',String(reviewing));
      by('pathMotion').hidden=reviewing;
      by('gapTools').hidden=!reviewing;
      if(!reviewing)by('gap_cases').value='';
      by('gapReading').hidden=!reviewing;
      for(const child of details.children){
        if(child.id!=='gapReading'&&child.id!=='pathID')child.hidden=reviewing;
      }
      details.title=reviewing?'선택한 ID의 표시 횟수입니다. 나무나 건물에 가려질 수 있습니다.':details.dataset.motionTitle;
    }
    by('pathClose').hidden=toolbar.hidden||!paired;
    details.hidden=toolbar.hidden||!paired||!by('stableLabels').checked;
    if(!by('stableLabels').checked)by('pathMagnify').checked=false;
    by('pathSlow').hidden=toolbar.hidden||!paired;
    by('pathPickHint').hidden=toolbar.hidden||!paired;
    if(toolbar.hidden||!paired)lastPair=null;
    zoom.hidden=details.hidden||!by('pathMagnify').checked;
    if((toolbar.hidden||!paired)&&by('pathSlow').getAttribute('aria-pressed')==='true')stop();
  }
  function position(o,t){
    const [x,y,h]=poses[t], [a,b]=o.pose;
    const c=Math.cos(h),s=Math.sin(h);
    return [x+c*a+s*b,y-s*a+c*b];
  }
  function metrics(layer,k,focus){
    if(k<6||!focus)return null;
    const samples=[];
    let held=0;
    for(let t=k-6;t<=k;t++){
      const o=layer[t].find(a=>a.id===focus.id&&a.segment===focus.segment);
      if(!o||o.predicted&&!by('motionPredict').checked)return null;
      if(o.predicted)held++;
      samples.push(position(o,t));
    }
    const [x0,y0]=samples[0],[xm,ym]=samples[3],[x1,y1]=samples[6];
    const h=poses[k-3][2];
    const bend=Math.cos(h)*(xm-(x0+x1)/2)-Math.sin(h)*(ym-(y0+y1)/2);
    return [Math.hypot(x1-x0,y1-y0),Math.abs(bend),held];
  }
  function describe(k,focus,preferred){
    if(!details||details.hidden)return;
    focusId=focus?.id??(preferred?Number(preferred):undefined);
    frameKey=k;
    if(isGap){
      const predicted=by('motionPredict').checked;
      const entry=(layer,t)=>layer[t].find(o=>o.id===focusId);
      const item=focus||entry(frames[0],k);
      const now=frames.map((layer,i)=>{
        const r=entry(layer,k);
        if(r)return r.predicted?(predicted?'예측':'예측 숨김'):'직접 관측';
        const why=!i&&item&&reasonText[baselineReasons[k].get(focusId+'/'+item.segment)];
        return why?'공백 · '+why:'공백';
      });
      const start=Math.max(0,k-6);
      const count=frames.map(layer=>{
        let n=0;
        for(let t=start;t<=k;t++){
          const car=entry(layer,t);
          if(car&&(predicted||!car.predicted))n++;
        }
        return n+'/'+(k-start+1);
      });
      const show=(id,v)=>by(id).innerHTML='<b>'+v[0]+'</b> → <b>'+v[1]+'</b>';
      by('pathID').textContent=(focusId===undefined?'선택한 차량 없음':'#'+focusId)+' · '+(k/30).toFixed(2)+'초';
      show('gapPresence',now);
      show('gapCount',count);
      return;
    }
    by('pathID').textContent=focus?'#'+focus.id+' · '+(k/30).toFixed(2)+'초':'표시할 차량 없음';
    const values=frames.map(f=>metrics(f,k,focus));
    if(values[0])by('pathID').textContent+=' · 관측 '+(7-values[0][2])+'/7';
    for(const [i,id] of ['pathStep','pathBend'].entries()){
      const out=by(id);
      if(values.some(v=>!v)){out.textContent='표시 이력 부족';continue;}
      const pair=values.map(v=>(v[i]*100).toFixed(1));
      out.innerHTML='<b>'+pair[0]+'</b> → <b>'+pair[1]+'</b> cm';
    }
  }
  function plot(ctx,k,layer,car,offset,color){
    // Past positions on fixed ground axes. A change of orbit never rotates the plot.
    const x=offset+W-87,y=104;
    const heading=poses[k][2],c=Math.cos(heading),s=Math.sin(heading);
    const [ax,ay]=position(car,k);
    ctx.save();
    ctx.translate(x,y);
    ctx.beginPath();ctx.rect(-81,-67,162,135);ctx.clip();
    ctx.strokeStyle='#284145';ctx.lineWidth=1;
    ctx.beginPath();
    for(let i=-4;i<=4;i++){
      const j=i*20+.5;
      ctx.moveTo(j,-68);ctx.lineTo(j,68);ctx.moveTo(-81,j);ctx.lineTo(81,j);
    }
    ctx.stroke();
    ctx.lineWidth=3;ctx.strokeStyle=color;ctx.fillStyle=color;
    ctx.beginPath();ctx.moveTo(0,0);
    for(let i=k-1;i>=Math.max(0,k-18);i--){
      const pt=layer[i].find(v=>v.id===car.id&&v.segment===car.segment);
      if(!pt||pt.predicted&&!by('motionPredict').checked)break;
      const [px,py]=position(pt,i),dx=px-ax,dy=py-ay;
      ctx.lineTo(10*(c*dx-s*dy),-10*(s*dx+c*dy));
    }
    ctx.stroke();
    ctx.beginPath();ctx.arc(0,0,4.2,0,Math.PI*2);ctx.fill();
    ctx.restore();
    ctx.fillStyle='#dceee9';ctx.font='15px "Malgun Gothic",sans-serif';
    ctx.fillText('0.6초 궤적 · 한 칸 2m',x-76,23);
  }
  function finish(c,index,k){
    lastPair=toolbar&&!toolbar.hidden&&by('motionCompare').checked&&view.width===2*W?{c,index,k}:null;
    if(lastPair&&isGap){
      const menu=by('gap_cases');
      if(menu.value!==''&&gapCases[Number(menu.value)][2]!==k)menu.value='';
    }
    if(!zoom||zoom.hidden||view.width!==W*2)return;
    const ctx=zoom.getContext('2d');
    ctx.fillStyle='#0c171e';ctx.fillRect(0,0,W*2,zoom.height);
    ctx.font='19px "Malgun Gothic",sans-serif';ctx.fillStyle='#cad7dc';
    const pair=frames.map(layer=>layer[k].find(o=>o.id===focusId&&(!o.predicted||by('motionPredict').checked)));
    const present=pair.filter(Boolean);
    zoom.dataset.frame=k;
    zoom.dataset.visible='false';
    zoom.dataset.focus=focusId??'';
    if(frameKey!==k||!present.length){
      ctx.fillText('이 시각에는 선택한 차량이 없습니다. 차량을 다시 선택하거나 다른 시각으로 이동하세요.',24,98);
      return;
    }
    // A gap on one side must leave its image intact. Take the common crop
    // from the only present pose, with no lookup at neighbouring times.
    const loc=present.map(o=>{
      const p=hasSourceCamera()?o.capturePose:o.pose;
      const q=world(p[0],p[1],o.body.size[2]*.47,index).map((a,i)=>a-c.eye[i]);
      const z=dot(q,c.f);
      return [W/2+F*dot(q,c.r)/z,H/2-F*dot(q,c.u)/z,z];
    });
    const [x,y,d]=loc.length===1?loc[0]:loc[0].map((a,i)=>(a+loc[1][i])/2);
    const visible=loc.some(([u,v,z])=>z>.5&&u>=0&&u<W&&v>=0&&v<H);
    zoom.dataset.visible=String(visible);
    // Same crop centre and pixel scale on both halves. Never move an
    // individual image to make its tracked car line up with the other.
    const w=W-176,h=zoom.height;
    const scale=Math.min(5,Math.max(1,74*d/(F*present[0].body.size[2])));
    const sw=w/scale,sh=h/scale;
    const sx=Math.max(0,Math.min(W-sw,x-sw/2)),sy=Math.max(0,Math.min(H-sh,y-sh*.53));
    for(let side=0;side<2;side++){
      const off=side*W,car=pair[side],color=side?'#89e5cf':'#ffd392';
      if(visible){
        for(const src of [view,ego])ctx.drawImage(src,off+sx,sy,sw,sh,off,0,w,h);
      }else{
        ctx.fillStyle='#bdc9cf';ctx.font='18px "Malgun Gothic",sans-serif';
        ctx.fillText('선택한 차량이 화면 밖에 있습니다.',off+18,100);
      }
      if(visible&&car){
        // The marker belongs to the diagnostic crop only, even if a
        // Gaussian hides the actual vehicle from this viewing direction.
        const p=hasSourceCamera()?car.capturePose:car.pose;
        const ground=world(p[0],p[1],0,index).map((a,i)=>a-c.eye[i]);
        const range=dot(ground,c.f);
        const u=(W/2+F*dot(ground,c.r)/range-sx)*scale;
        const v=(H/2-F*dot(ground,c.u)/range-sy)*scale;
        if(range>.5&&u>8&&u<w-8&&v>=3&&v<h-15){
          ctx.save();ctx.translate(off+u,v);
          ctx.fillStyle=color;ctx.strokeStyle='#031318';ctx.lineWidth=1.4;
          ctx.beginPath();ctx.moveTo(0,1);ctx.lineTo(6,12);ctx.lineTo(-6,12);
          ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();
        }
      }
      const label=(side?'보정 후':'보정 전')+'   #'+focusId+'   '+(!car?'표시 없음':car.predicted?'예측':'관측')+(visible?'   ×'+scale.toFixed(1):'');
      ctx.font='bold 16px "Malgun Gothic",sans-serif';
      ctx.fillStyle='#081419eb';ctx.fillRect(off,0,ctx.measureText(label).width+24,31);
      ctx.fillStyle=color;ctx.fillText(label,off+10,22);
      if(car)plot(ctx,k,frames[side],car,off,color);
      else{
        const reason=!side&&reasonText[baselineReasons[k].get(focusId+'/'+present[0].segment)];
        ctx.fillText('표시 공백',off+w+19,85);
        ctx.fillStyle='#cad7dc';ctx.font='15px "Malgun Gothic",sans-serif';
        ctx.fillText(reason||'이 시각의 기록 없음',off+w+19,110);
      }
    }
    if(!visible)return;
    overlay.save();overlay.lineWidth=1.8;
    for(const off of [0,W]){
      overlay.strokeStyle=off?'#89e5cf':'#ffd392';
      overlay.beginPath();
      const r=Math.max(14,.9*F*present[0].body.size[2]/Math.max(1,d));
      for(const sign of [-1,1]){
        const px=off+x+sign*r;
        overlay.moveTo(px-4*sign,y-8);overlay.lineTo(px,y-8);
        overlay.lineTo(px,y+8);overlay.lineTo(px-4*sign,y+8);
      }
      overlay.stroke();
    }
    overlay.restore();
  }
  function magnified(){return !!zoom&&!zoom.hidden;}
  return {prepare,sync,owns,modes,describe,finish,magnified};
})();
