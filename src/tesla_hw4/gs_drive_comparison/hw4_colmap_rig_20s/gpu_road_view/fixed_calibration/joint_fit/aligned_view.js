/* One aligned export, two views. Offline edits never mutate the forward rows.
   Bookmarks below refer only to this recorded demo. No estimator reads them. */
const alignedReview=(()=>{
  const by=id=>document.getElementById(id);
  const feeds=['left_pillar','front','right_pillar','left_repeater','back','right_repeater'];
  const proof={observed:'3D 관측',mask:'2D 마스크 확인',patch:'영상 무늬 확인',motion:'직전 궤적',seam:'카메라 경계'};
  const samples=[
    ['pickup',37,16,31,'1.23초 · 픽업'],
    ['turn',195,91,233,'6.50초 · 전방에서 필러'],
    ['seam',445,395,562,'14.83초 · 끊김'],
    ['twins',481,395,562,'16.03초 · 중복'],
    ['blue',492,463,602,'16.40초 · 짧은 예측'],
    ['row',114,60,60,'3.80초 · 정지 가설']
  ];
  const holds=[
    ['right',95,58,'3.17초 · 오른쪽 필러','right_pillar'],
    ['long',260,232,'8.67초 · 마스크 유지','chase',-.952,.53,23],
    ['clear',269,259,'8.97초 · 궤적 유지','chase',-1.103,.43],
    ['risk',310,322,'10.33초 · 예측 중단','left_pillar'],
    ['far',395,415,'13.17초 · 영상으로 연결','chase',1.406,.43],
    ['same',492,463,'16.40초 · 같은 결과','chase']
  ];
  const withheld={uncertain:'위치 불확실',existence:'존재 확률 낮음',conflict:'다른 ID와 충돌',
    occupied:'다른 차체와 겹침',unconfirmed:'관측 부족'};
  let layers, activeSample, savedKey, series, panel, note;
  let dynamic,holdPanel,fixedSeries;
  let linkOpened=false, loop=null, gaps=[];

  function validate(db,clock,hold=null){
    if(db.hz!==36 || db.fps!==clock.fps || db.timing!=='front' || db.offsets?.front!==0 ||
       db.seq.length!==clock.sourceSeq.length || db.stamps?.length!==db.seq.length ||
       feeds.some(c=>!Number.isInteger(db.offsets[c]) || Math.abs(db.offsets[c])>=25 ||
          db.detectors[c]!== (c==='back'?'m':'n')))throw Error('차량 관측의 카메라 시각을 확인하세요.');
    let last=new Map();
    db.frames.forEach((rows,k)=>{
      if(feeds.some(c=>db.stamps[k][c]!==null && db.stamps[k][c]!==db.seq[k]+db.offsets[c]))
        throw Error('차량 영상의 원본 프레임 번호가 달라요.');
      const now=new Map();
      for(const row of rows){
        const label=row[17],key=row[0]+'/'+row[1],age=db.seq[k]-row[15];
        const d=hold?.maps[k].get(row[0]);
        if(hold&&(!d||d[1]!==row[1]||d[2]!==row[15]||d[7]!==label||row[12]&&d[6]<hold.minimum))
          throw Error('차량 유지 판단과 화면 기록이 달라요.');
        if(!Object.hasOwn(proof,label) || !Number.isInteger(age) ||
           (row[12] ? label==='observed'||age<=0||(!hold&&age>(label==='motion'?2:6))||last.get(key)!==row[15]
                    : label!=='observed'||age!==0))
          throw Error('차량 예측에 연결할 최근 관측이 없어요.');
        now.set(key,row[15]);
      }
      last=now;
    });
  }
  function buildReference(db,clock,rig,hash,raw){
    const result=db.stationary;
    if(!result?.summary?.accepted)return null;
    if(result.frames.length!==db.frames.length)throw Error('정지 가설 시각을 확인하세요.');
    const frames=db.frames.map(group=>group.slice()), surfaces=db.surfaces.map(group=>group.slice());
    for(const [k,edits] of result.frames.entries()){
      const done=new Set();
      for(const [j,id,segment,x,y,yaw,a,b,angle,rx,ry,proj] of edits){
        const r=frames[k][j], patch=surfaces[k][j];
        if(!r || r[0]!==id||r[1]!==segment||done.has(j)||!result.tracks[id+'/'+segment]||
           ![x,y,yaw,a,b,angle,rx,ry].every(Number.isFinite))throw Error('정지 차량 정보가 맞지 않아요.');
        done.add(j);
        frames[k][j]=[id,segment,x,y,yaw,a,b,angle,0,0,rx,ry,r[12],'stopped',...r.slice(14)];
        surfaces[k][j]=patch&&proj?{...patch,...proj}:null;
      }
    }
    const ref=stableVehicleUI.prepare({...db,frames,surfaces},clock,rig,hash,raw);
    for(const group of ref)for(const item of group)item.offlineAnchor=!!result.tracks[item.id+'/'+item.segment];
    return ref;
  }

  function decisionMaps(db,decisions){
    return decisions.map((group,k)=>{
      const map=new Map();
      for(const d of group){
        const [id,,last,p,lateral,depth,support,reason]=d;
        if(map.has(id)||last>db.seq[k]||!d.slice(0,7).every(Number.isFinite)||support<0||support>p||p>1||
           Math.min(lateral,depth)<0||(!Object.hasOwn(proof,reason)&&!Object.hasOwn(withheld,reason)))
          throw Error('차량 유지 판단을 확인하세요.');
        map.set(id,d);
      }
      return map;
    });
  }

  function checkMotionPair(db,clock){
    const {minimum,decisions}=db.hold;
    if(!(minimum>0&&minimum<1)||decisions.length!==db.frames.length)
      throw Error('차량 유지 기록을 확인하세요.');
    const hold={maps:decisionMaps(db,decisions),minimum};
    validate(db,clock,hold);
    validate({...db,frames:db.fit.frames},clock,hold);
  }

  function buildAdaptive(db,clock,rig,hash,raw){
    const {frames,decisions,corrections,minimum}=db.adaptive;
    if(!(minimum>0&&minimum<1)||[decisions,frames,corrections].some(l=>l.length!==db.frames.length))
      throw Error('차량별 예측 기록의 길이 또는 기준을 확인하세요.');
    const maps=decisionMaps(db,decisions);
    const surfaces=frames.map((rows,k)=>{
      const old=db.frames[k];
      if(old.filter(r=>!r[12]).length!==rows.filter(r=>!r[12]).length)
        throw Error('두 방식의 관측 수가 달라요.');
      return rows.map((r,j)=>{
        if(r[12])return null;
        if(!old[j]||old[j][12]||old[j][0]!==r[0]||old[j][1]!==r[1])
          throw Error('두 방식의 차량 번호가 달라요.');
        const base=db.surfaces[k][j];
        if(!Object.hasOwn(corrections[k],j))return base;
        const patch=corrections[k][j];
        return patch?{...base,...patch}:null;
      });
    });
    dynamic={maps,minimum,seq:db.seq};
    const obj={...db,frames,surfaces};
    validate(obj,clock,dynamic);
    return stableVehicleUI.prepare(obj,clock,rig,hash,raw);
  }

  function prepare(db,clock,rig,hash,raw,frames){
    validate(db,clock);
    const forward=stableVehicleUI.prepare(db,clock,rig,hash,raw);
    const review=buildReference(db,clock,rig,hash,raw);
    layers=frames;
    frames.aligned=forward;
    if(review)frames.stationary=review;
    if(db.adaptive)frames.adaptive=buildAdaptive(db,clock,rig,hash,raw);
    addControls();
  }

  function jumpHold(sample){
    if(locked())return;
    stop();viewerHome();
    activeSample=sample;savedKey=null;
    by('vehicles').checked=true;
    by('fixedDiff').checked=false;
    by('motionPredict').checked=true;
    by('motionCompare').checked=true;
    by('stableLabels').checked=!!sample;
    by('motionMode').value='adaptive';
    if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
      by('mode').value='rightRoad';
      by('mode').dispatchEvent(new Event('change',{bubbles:true}));
    }
    if(sample){
      if(sample[5]!==undefined)orbitTo(sample[5],sample[6]??.23,sample[7]??17);
      stableVehicleUI.focus(sample[2]);
    }else stableVehicleUI.focusNearest();
    by('sourceCamera').value=sample?.[4]||'chase';
    by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
    at(playbackTime(sample?.[1]||0));
    if(!sample)startPlayback();
  }

  function addControls(){
    if(panel)return;
    panel=document.createElement('div');
    panel.id='alignedChecks';
    panel.className='stableExamples';
    panel.innerHTML='<strong>차량 비교</strong>';
    by('stableReview').prepend(panel);
    if(dynamic){
      holdPanel=document.createElement('div');
      holdPanel.id='holdChecks';holdPanel.className='stableExamples';
      holdPanel.innerHTML='<strong>유지 시간 비교</strong><button id="hold_full" type="button">▶ 20초 전체 재생</button>';
      by('stableReview').prepend(holdPanel);
      const zoom=document.createElement('canvas');
      zoom.id='holdZoom';zoom.width=2*W;zoom.height=166;zoom.hidden=true;
      zoom.setAttribute('aria-label','선택한 차량을 같은 위치에서 확대한 화면. 왼쪽 기존, 오른쪽 차량별 유지.');
      by('sourceWrap').after(zoom);
      by('hold_full').onclick=()=>jumpHold(null);
      for(const h of holds){
        const [name,k,id,label]=h;
        if(!dynamic.maps[k]?.has(id))continue;
        const b=document.createElement('button');
        b.id='hold_'+name;b.type='button';b.textContent=label;
        b.onclick=()=>jumpHold(h);
        holdPanel.append(b);
      }
    }
    by('stableReview').querySelector('.stableSummary').append(by('stableSingle'));
    for(const sample of samples){
      const [name,k,id,prev,label]=sample;
      const group=name==='row'?layers.stationary:layers.aligned;
      if(!group?.[k].some(o=>o.id===id&&(name!=='row'||o.offlineAnchor)))continue;
      const b=document.createElement('button');
      b.type='button';b.textContent=label;b.id='track_'+name;
      b.onclick=()=>jump(sample);
      panel.append(b);
    }
    const strip=document.createElement('div');
    strip.id='alignedTrace';strip.hidden=true;
    strip.innerHTML=`<div class="traceLegend">
      <strong id="alignedTitle"></strong>
      <span>3D 관측</span><span>영상으로 확인한 예측</span><span>궤적만 연장</span><span>공백</span>
      <output id="alignedText"></output></div>
      <div id="holdDetail" hidden></div>
      <div class="traceScrub"><canvas id="alignedBars" height="20"></canvas>
      <input id="alignedScrub" type="range" min="0" value="0" step="1" aria-label="선택한 차의 관측 시각"></div>
      <div class="traceReview">
        <button type="button" id="traceSlow" aria-pressed="false">현재 구간 ¼배속 반복</button>
        <output id="traceWindow"></output>
        <button type="button" id="tracePrev" aria-label="이전 미관측 구간">‹ 이전</button>
        <span id="traceCount"></span>
        <button type="button" id="traceNext" aria-label="다음 미관측 구간">다음 ›</button>
      </div>`;
    by('stableReview').append(strip);
    const scrub=by('alignedScrub');
    scrub.oninput=()=>{
      if(locked())return;
      stop();at(playbackTime(Number(scrub.value)));
    };
    by('traceSlow').onclick=()=>toggleLoop();
    by('tracePrev').onclick=()=>seekEvent(-1);
    by('traceNext').onclick=()=>seekEvent(1);
    note=document.createElement('span');note.id='alignedNote';note.hidden=true;
    by('stableCounts').after(note);
  }

  function seekEvent(step){
    if(locked()||!gaps.length)return;
    const k=playbackIndex(frame);
    const gap=step<0 ? gaps.findLast(g=>g.end<k) : gaps.find(g=>g.start>k);
    if(gap){stop();at(playbackTime(gap.start));}
  }
  function cancelLoop(){
    if(!loop)return;
    const path=loop.path;
    loop=null;
    const btn=by(path?'pathSlow':'traceSlow');
    btn.setAttribute('aria-pressed','false');
    btn.textContent=path?'¼배속 반복':'현재 구간 ¼배속 반복';
    by('traceWindow').textContent='';
  }
  function toggleLoop(path=false){
    if(locked())return;
    if(loop){stop();update();return;}
    const k=playbackIndex(frame);
    stop();
    const first=Math.max(0,k-18),last=Math.min(playFrames-1,k+18);
    loop={first,last,next:0,path};
    const btn=by(path?'pathSlow':'traceSlow');
    btn.setAttribute('aria-pressed','true');
    btn.textContent='반복 멈춤';
    by('traceWindow').textContent=(first/playHz).toFixed(2)+' – '+(last/playHz).toFixed(2)+'초 · ¼배속';
    playing=true;
    by('play').textContent='일시정지';
    at(playbackTime(first));
    playRequest=requestAnimationFrame(replayStep);
  }
  function replayStep(now){
    if(!playing||!loop)return;
    // A slow GPU must still show every intervening frame exactly once.
    if(locked()||by('stableReview').hidden||(loop.path?by('pathSlow').hidden:by('alignedTrace').hidden)){stop();return;}
    if(!drawing&&!dirty&&document.body.dataset.rendered===String(frame)){
      if(!loop.next)loop.next=now+4000/playHz;
      if(now>=loop.next){
        const k=playbackIndex(frame);
        loop.next=now+4000/playHz;
        at(playbackTime(k>=loop.last?loop.first:k+1));
      }
    }
    playRequest=requestAnimationFrame(replayStep);
  }

  function jump(sample){
    if(locked())return;
    const [name,k,id]=sample;
    activeSample=sample;
    stop();viewerHome();
    by('vehicles').checked=true;
    by('fixedDiff').checked=false;
    by('motionPredict').checked=true;
    by('motionCompare').checked=true;
    by('stableLabels').checked=true;
    by('motionMode').value=name==='row'?'stationary':'aligned';
    if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
      by('mode').value='rightRoad';
      by('mode').dispatchEvent(new Event('change',{bubbles:true}));
    }
    // Maintain a common ego pivot across the two views, including the rear seam.
    if(name==='twins')orbitTo(1.07,.52,18);
    if(name==='pickup')orbitTo(2.37,.58,15);
    if(name==='row')by('sourceCamera').value='right_pillar';
    stableVehicleUI.focus(id);
    by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
    at(playbackTime(k));
  }

  function sync(kind){
    if(!panel)return;
    const adaptive=kind==='adaptive',enabled=adaptive||kind==='aligned'||kind==='stationary';
    panel.hidden=!enabled||adaptive;
    if(holdPanel){
      holdPanel.hidden=!enabled;
      for(const b of holdPanel.querySelectorAll('button'))
        b.setAttribute('aria-pressed',String(adaptive&&b.id==='hold_'+activeSample?.[0]));
    }
    by('stableExamplesOld').hidden=enabled||pathReview.owns(kind);
    note.hidden=!enabled;
    if(!enabled||!by('stableLabels').checked)by('alignedTrace').hidden=true;
    for(const button of panel.querySelectorAll('button')){
      const active=activeSample&&button.id==='track_'+activeSample[0];
      button.setAttribute('aria-pressed',String(Boolean(active)));
    }
    note.textContent=adaptive?'같은 3D 관측과 차량 ID를 사용해요. 주황색 ID는 예측이고, 존재 확률은 모델의 추정값이에요.':
      kind==='stationary'?'오프라인 검토 · 이후 관측을 쓴 정지 가설입니다. 주차 여부와 앞뒤 방향은 확정할 수 없어요.':
      by('motionCompare').checked?'왼쪽과 오른쪽은 별도로 추적했어요. 같은 차의 ID 번호는 달라질 수 있어요.':'기록 재생 · 카메라 시각을 맞춘 뒤 이전 관측부터 순서대로 처리했어요.';
  }

  function sourceId(id,offset){
    if(offset || !by('motionCompare').checked || by('motionMode').value!=='aligned')return id;
    return activeSample && Number(id)===activeSample[2]?String(activeSample[3]):null;
  }
  function describe(k,selected){
    if(!panel)return;
    const trace=by('alignedTrace'), kind=by('motionMode').value;
    trace.hidden=(panel.hidden&&kind!=='adaptive')||!selected||!by('stableLabels').checked;
    if(trace.hidden)return;
    const adaptive=kind==='adaptive';
    const key=kind+'/'+selected;
    const scrub=by('alignedScrub'),plot=by('alignedBars');
    if(key!==savedKey){
      savedKey=key;
      series=layers[kind].map(list=>list.find(o=>String(o.id)===String(selected)));
      fixedSeries=adaptive?layers.aligned.map(list=>list.find(o=>String(o.id)===String(selected))):null;
      const any=(o,j)=>o||fixedSeries?.[j];
      const start=series.findIndex(any), end=series.findLastIndex(any);
      if(start===-1){trace.hidden=true;savedKey=null;return;}
      const lo=Math.max(0,start-4),hi=Math.min(series.length-1,end+4);
      scrub.min=lo;scrub.max=hi;
      plot.width=4*(hi-lo+1);
      const ctx=plot.getContext('2d');
      const colors={observed:'#74d8c6',mask:'#8eb9f7',patch:'#8eb9f7',motion:'#f6c379',seam:'#f6c379'};
      for(let j=lo;j<=hi;j++){
        if(adaptive){
          ctx.fillStyle=colors[fixedSeries[j]?.evidence]||'#354350';
          ctx.fillRect(4*(j-lo),0,4,8);
        }
        ctx.fillStyle=colors[series[j]?.evidence]||'#354350';
        ctx.fillRect(4*(j-lo),adaptive?12:0,4,adaptive?8:plot.height);
      }
      gaps=[];
      for(let j=start;j<=end;j++){
        if(series[j]&&!series[j].predicted)continue;
        const prev=gaps.at(-1);
        if(prev&&prev.end===j-1)prev.end=j;
        else gaps.push({start:j,end:j});
      }
      const real=series.filter(o=>o&&!o.predicted).length;
      const held=series.filter(o=>o?.predicted).length;
      by('alignedTitle').textContent='#'+selected+' · 관측 '+real+' / 예측 '+held+'프레임';
      trace.classList.toggle('dynamicTrace',adaptive);
      by('holdDetail').hidden=!adaptive;
    }
    scrub.value=k;
    const visible=k>=Number(scrub.min)&&k<=Number(scrub.max);
    trace.classList.toggle('outside',!visible);
    const o=series[k];
    const pos=gaps.findIndex(g=>k>=g.start&&k<=g.end);
    by('tracePrev').disabled=!gaps.length||gaps[0].end>=k;
    by('traceNext').disabled=!gaps.length||gaps.at(-1).start<=k;
    by('traceCount').textContent=!gaps.length?'연속 관측':pos===-1?'미관측 '+gaps.length+'구간':
      '미관측 '+(pos+1)+' / '+gaps.length;
    const record=adaptive?dynamic.maps[k].get(Number(selected)):null;
    const reason=record?withheld[record[7]]:null;
    const label=!o?(reason?'중단 · '+reason:'표시 공백'):o.predicted&&!by('motionPredict').checked?'예측 숨김':
      (o.offlineAnchor?'정지 가설 · ':'')+proof[o.evidence]+(o.predicted?' · '+Math.round(o.age*1000/36)+'ms':'');
    by('alignedText').textContent=(k/30).toFixed(2)+'초 · '+label;
    if(adaptive){
      const visibleStatus=item=>!item?'공백':!item.predicted?'관측':by('motionPredict').checked?'예측':'숨김';
      const summary=by('holdDetail');
      const old=visibleStatus(fixedSeries[k]),current=visibleStatus(o);
      let line='위 · 기존 '+old+'　 아래 · 차량별 '+current;
      if(record){
        const [,,stamp,p,side,depth,score]=record;
        line+='　 존재 확률 '+(p*100).toFixed(1)+'%　 가로 σ '+side.toFixed(2)+' m　 깊이 σ '+depth.toFixed(2)+' m';
        if(reason||o?.predicted)line+='　 유지 점수 '+score.toFixed(3)+' / 기준 '+dynamic.minimum.toFixed(2);
        if(reason)line+='　 마지막 관측 후 '+Math.round((dynamic.seq[k]-stamp)*1000/36)+'ms';
      }
      summary.textContent=line;
      summary.title='σ는 시선 기준 위치의 추정 표준편차예요. 유지 점수는 존재 확률에 위치 불확실성까지 반영해요. 겹침이나 다른 ID와의 충돌은 따로 확인해요.';
    }
    scrub.setAttribute('aria-valuetext',by('alignedText').textContent);
  }
  // Magnify the same two rendered regions before drawing the focus brackets.
  // Use this tick only. An empty pair has no inferred or borrowed centre.
  function finish(c,index,k){
    const out=by('holdZoom');
    if(!out)return;
    out.hidden=!(by('motionMode').value==='adaptive'&&by('motionCompare').checked&&
      by('vehicles').checked&&by('stableLabels').checked&&view.width===2*W&&
      !by('stableReview').hidden&&!by('alignedTrace').hidden&&fixedSeries&&savedKey);
    if(out.hidden)return;
    const a=fixedSeries[k],b=series[k],ref=b||a;
    const ctx=out.getContext('2d'),id=savedKey.split('/')[1],h=out.height;
    out.dataset.focus=id;out.dataset.frame=k;
    ctx.fillStyle='#0d171c';ctx.fillRect(0,0,W*2,h);
    ctx.font='bold 19px "Malgun Gothic",sans-serif';
    const loc=hasSourceCamera()?ref?.capturePose:ref?.pose;
    const p=loc&&world(loc[0],loc[1],ref.body.size[2]*.47,index).map((v,i)=>v-c.eye[i]);
    const d=p?dot(p,c.f):0;
    const x=d>.5?W/2+F*dot(p,c.r)/d:-1,y=d>.5?H/2-F*dot(p,c.u)/d:-1;
    if(x<0||y<0||x>=W||y>=H){
      ctx.fillStyle='#acbec8';ctx.textAlign='center';
      ctx.fillText('#'+id+(ref?' · 현재 화각 밖':' · 양쪽 모두 표시 공백'),W,h/2+6);
      ctx.textAlign='left';return;
    }
    const scale=Math.max(1,Math.min(5,78*d/(F*ref.body.size[2])));
    const sw=W/scale,sh=h/scale;
    const sx=Math.max(0,Math.min(W-sw,x-sw/2)),sy=Math.max(0,Math.min(H-sh,y-sh*.55));
    const status=o=>!o?'공백':!o.predicted?'관측':by('motionPredict').checked?'예측':'예측 숨김';
    for(const off of [0,W]){
      for(const src of [view,ego])ctx.drawImage(src,off+sx,sy,sw,sh,off,0,W,h);
      const label=(off?'차량별':'기존')+'   #'+id+'  '+status(off?b:a);
      ctx.fillStyle='#0a161de8';ctx.fillRect(off,0,ctx.measureText(label).width+28,35);
      ctx.fillStyle=off?'#87ecd5':'#ffd490';ctx.fillText(label,off+12,24);
    }
    ctx.fillStyle='#0a161d';ctx.fillRect(W-1,0,2,h);
    out.title='선택한 차량의 동일 좌표를 양쪽에서 '+scale.toFixed(1)+'배 확대';
    overlay.save();overlay.lineWidth=1.5;
    for(const off of [0,W]){
      overlay.strokeStyle=off?'#87ecd5':'#ffd490';
      overlay.beginPath();
      for(const side of [-1,1]){
        const sideX=off+x+side*Math.max(16,1.15*F*ref.body.size[2]/d);
        overlay.moveTo(sideX-side*5,y-8);overlay.lineTo(sideX,y-8);
        overlay.lineTo(sideX,y+8);overlay.lineTo(sideX-side*5,y+8);
      }
      overlay.stroke();
    }
    overlay.restore();
  }
  function openRequested(){
    if(linkOpened||!panel)return;
    const name=new URLSearchParams(location.search).get('review');
    const btn=by('path_'+name)||by('hold_'+name)||by('track_'+name);
    if(!btn)return;
    linkOpened=true;
    requestAnimationFrame(()=>{if(!locked())btn.click();else linkOpened=false});
  }
  function clear(){activeSample=null;savedKey=null;}
  return {prepare,toggleLoop,checkMotionPair,sync,sourceId,describe,finish,openRequested,clear,cancelLoop};
})();
