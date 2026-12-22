/* Exposure-aligned motion for one existing viewer. No future links in the causal layer. */
const motionPanel=(()=>{
  const by=id=>document.getElementById(id);
  const pick=by('motionMode'), compare=by('motionCompare'), predict=by('motionPredict');
  const names={near:'근거리 위치·방향 보정',heading:'오프라인 앞뒤 판별',stable:'후방 26m · 차체 고정과 운동 상태',dynamics:'자차 동역학',raw:'기존 자동 추적',causal:'순차 추정',offline:'전체 구간 추정'};
  let frames,forecasts;
  let inspector=null;
  let signals=null,lastSignal=-1;
  const hasDynamics=()=>!!frames?.dynamics;
  names.continuity='짧은 미검출 연결';
  names.aligned='기존 시간 제한';
  names.adaptive='차량별 동적 유지';
  names.stationary='정지 차량 검토';
  names.telemetry="기존 · 동적 유지";
  names.kinematic="운동 상태 보정";
  names.gap="차량 표시 안정화";
  names.multi="6카메라 3D 매칭";
  names.identity='가림 대응 · 차량 ID와 운동';
  names.crossing='차량 방향·위치 연속 보정';
  names.imm="차량별 운동 모델 · IMM";
  names.world="정지 고정 · 이동 예측";
  const tracked=kind=>['identity','crossing','imm','world','multi','gap','kinematic','telemetry','adaptive','aligned','stationary','continuity','near','stable','heading'].includes(kind);
  function withPredictions(patch,db,near,clock){
    if(patch.schema!==1||['source','rig','hybrid','fps'].some(key=>patch[key]!==db[key])||
       patch.seq.length!==near.length||patch.frames.length!==near.length||
       patch.seq.some((s,k)=>s!==db.seq[k]))throw Error('예측 시각 또는 카메라 불일치');
    return near.map((base,k)=>{
      const active=new Set(base.map(o=>o.id));
      const extra=patch.frames[k].map(row=>{
        const [id,ref,x,y,yaw,a,b,theta,rx,ry,score]=row;
        const src=near[ref]?.find(o=>o.id===id);
        if(row.length!==11||!row.every(Number.isFinite)||!Number.isInteger(ref)||ref>=k||
           active.has(id)||!src||src.predicted||src.last!==db.seq[ref]||
           db.seq[k]-src.last>4||score<0||score>1)throw Error('유효하지 않은 예측');
        for(let n=ref+1;n<k;n++){
          if(near[n].some(o=>o.id===id&&(!o.predicted||o.segment!==src.segment)))
            throw Error('이전 관측 또는 차량 변경을 건너뛴 예측');
        }
        active.add(id);
        return {...src,pose:[x,y,yaw],capturePose:hw4RegisterCapture([a,b,theta],k,clock),
          relative:[rx,ry],predicted:true,event:'predict',gain:0,bridged:true};
      });
      return base.concat(extra);
    });
  }
  // An offline correction changes only front/back. Rotate the photo's
  // vehicle-local coordinates too so the same pixels stay on the same side.
  function reviewedHeadings(input,keys){
    const reverse=new Set(keys);
    const flip=p=>[p[0],p[1],Math.atan2(-Math.sin(p[2]),-Math.cos(p[2]))];
    return input.map(rows=>rows.map(o=>{
      if(!reverse.has(o.id+'/'+o.segment))return o;
      const f=o.body.photo;
      const photo=f?{...f,eye:f.eye.map((x,i)=>i<2?-x:x),
        axes:f.axes.map((x,i)=>i<6?-x:x)}:null;
      return {...o,body:{...o.body,photo},pose:flip(o.pose),
        capturePose:o.capturePose?flip(o.capturePose):null};
    }));
  }
  const dynPair=()=>hasDynamics()&&selected()==='dynamics';
  function signalTick(k){
    if(k===lastSignal||!signals)return;
    lastSignal=k;
    const [v,steer,turn,a,lat]=signals[k];
    const val=(num,n,unit)=>num==null?'–':num.toFixed(n)+unit;
    by('egoKph').textContent=val(v*3.6,1,' km/h');
    by('egoSteer').textContent=val(steer,1,'°');
    by('egoTurn').textContent=val(turn,1,'°/s');
    by('egoLong').textContent=val(a,2,' m/s²');
    by('egoLat').textContent=val(lat,2,' m/s²');
  }
  function example(id,k){
    if(locked()||!hasDynamics())return;
    stop();
    by('vehicles').checked=true;by('fixedDiff').checked=false;
    viewerHome();
    const target=frames.dynamics[k]?.find(v=>v.id===id)?.pose;
    if(target&&target[1]<-3&&Math.abs(target[0])>8)
      orbitTo(Math.atan2(-target[0]-.42,-target[1]),.33);
    if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
      by('mode').value='rightRoad';
      by('mode').dispatchEvent(new Event('change',{bubbles:true}));
    }
    pick.value='dynamics';predict.checked=true;
    compare.checked=true;
    by('vehicleTrace').open=true;
    by('traceId').value=String(id);
    sync(mode);
    inspector.refresh();
    // A vehicle shortcut also changes the orbit, so refresh the source tab and hint.
    by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
    at(playbackTime(k));
  }
  function setupExamples(){
    by('egoReview').hidden=false;
    by('egoValues').title='자차 센서로 추정한 속도와 요 레이트, 핸들 각도, 전진 및 오른쪽 방향 가속도입니다.';
    for(const b of by('egoExamples').querySelectorAll('button[data-vehicle]')){
      b.onclick=()=>example(+b.dataset.vehicle,+b.dataset.at);
    }
    by('endMotionReview').onclick=()=>{
      compare.checked=false;by('vehicleTrace').open=false;
      sync(mode);update();
    };
  }
  function diagnostics(base,imageTracks){
    const pane=by('vehicleTrace');
    if(!pane)return null;
    const list=by('traceId'),output=by('traceReading'),plot=by('tracePlot');
    const cams={front:'전방',left_pillar:'왼쪽 필러',right_pillar:'오른쪽 필러',
      left_repeater:'왼쪽 리피터',right_repeater:'오른쪽 리피터',back:'후방'};
    const memo=new Map();
    base.forEach((row,k)=>{
      for(const o of row){
        const item=memo.get(o.id)||{start:k,count:0,shape:null};
        item.shape=o.body.shape||item.shape;item.end=k;item.count++;memo.set(o.id,item);
      }
    });
    const visible=[...memo.entries()].sort((a,b)=>b[1].count-a[1].count||a[0]-b[0]);
    const clock=k=>(k/drivePlayback.fps).toFixed(2);
    for(const [id,s] of visible){
      const kind={cargo:'탑차',pickup:'픽업',round:'승용차'}[s.shape]||'차량';
      list.add(new Option('#'+id+'  '+kind+'   ·   '+clock(s.start)+'~'+clock(s.end)+'초',id));
    }
    if(!visible.length)return null;
    pane.hidden=false;
    const sources=imageTracks.map(rows=>{
      const result=new Map();
      for(const [c,items] of Object.entries(rows)){
        for(const o of items)if(o.track_id!=null){
          if(!result.has(o.track_id))result.set(o.track_id,new Set());
          result.get(o.track_id).add(cams[c]||c);
        }
      }
      return result;
    });
    const ahead=by('motionForecast'),score=by('forecastReading');
    const prevCheck=by('forecastPrev'),nextCheck=by('forecastNext');
    function checkAhead(k,point){
      ahead.hidden=!data.dyn||!forecasts||!point;
      if(ahead.hidden)return;
      const before=data.checked.filter(j=>j<k).at(-1),after=data.checked.find(j=>j>k);
      prevCheck.disabled=before===undefined;
      nextCheck.disabled=after===undefined;
      prevCheck.onclick=()=>{if(before!==undefined)jump(before)};
      nextCheck.onclick=()=>{if(after!==undefined)jump(after)};
      score.replaceChildren();
      const rows=forecasts[k].filter(row=>row[0]===active);
      ahead.title='현재 검출 상자의 하단 중앙과 6프레임 전 예측을 원본 640×416에서 비교합니다. 숫자가 작을수록 검출에 가깝습니다. 실제 거리 오차와는 다릅니다.';
      if(!rows.length){
        const prior=data.points[k-6-data.start];
        score.textContent=point.b?.predicted||!point.b?'직접 관측이 없어 비교를 건너뜁니다.':
          !prior?.b||prior.b.predicted?'6프레임 전 관측이 없습니다.':
          prior.b.segment!==point.b.segment?'이전 차와 분리해 예측 비교에서 제외했습니다.':
          '차량이 화면 끝에서 잘려 검증에서 제외했습니다.';
        return;
      }
      for(const [,cam,a,b] of rows){
        const line=document.createElement('div');
        for(const [name,txt] of [['',cams[cam]||cam],['oldScore','기존 '+a.toFixed(1)+' px'],['newScore','동역학 '+b.toFixed(1)+' px']]){
          const part=document.createElement('span');
          part.className=name;part.textContent=txt;line.append(part);
        }
        score.append(line);
      }
    }
    const scene=by('traceGraph'),cursor=by('traceCursor');
    let data,active=-1,last=-1;
    const number=x=>Number(x).toFixed(2);
    const degrees=(x,y)=>Math.abs(Math.atan2(Math.sin(x-y),Math.cos(x-y)))*180/Math.PI;
    function select(){
      active=Number(list.value);last=-1;
      const range=memo.get(active);
      const points=[];
      let peak=0,max=-1;
      for(let k=range.start;k<=range.end;k++){
        const a=frames.causal[k].find(o=>o.id===active),b=(dynPair()?frames.dynamics:frames.offline)[k].find(o=>o.id===active);
        const value=a&&b?Math.hypot(a.capturePose[0]-b.capturePose[0],a.capturePose[1]-b.capturePose[1]):null;
        if(value!==null&&value>max){max=value;peak=k}
        points.push({k,a,b,value});
      }
      const checked=forecasts?points.filter(p=>forecasts[p.k].some(r=>r[0]===active)).map(p=>p.k):[];
      data={...range,points,max,peak,dyn:dynPair(),checked};
      by('traceLegend').textContent=data.dyn?'촬영 시각의 위치 차이 (m) · 주황색은 미관측 예측':'순차와 전체 구간의 위치 차이 (m) · 주황색은 순차 예측';
      by('traceStart').textContent=clock(data.start)+'초';
      by('traceEnd').textContent=clock(data.end)+'초';
      by('tracePeak').textContent=max>=0?'최대 차이 '+number(max)+' m 보기':'비교 자료 없음';
      by('tracePeak').disabled=max<0;
      plot.setAttribute('aria-label','#'+active+(data.dyn?' 이전 순차와 동역학 위치 차이':' 순차와 전체 구간 추정 위치 차이'));
      paint();
    }
    function paint(){
      if(!data||!pane.open)return;
      const width=scene.clientWidth,height=80,dpr=Math.min(2,devicePixelRatio||1);
      if(!width)return;
      plot.width=Math.round(width*dpr);plot.height=Math.round(height*dpr);
      const ctx=plot.getContext('2d');
      ctx.scale(dpr,dpr);
      const max=Math.max(.1,data.max),dx=(width-4)/Math.max(1,data.end-data.start);
      let prev=null;
      for(const pt of data.points){
        const x=data.end===data.start?width/2:2+(pt.k-data.start)*dx;
        if(pt.a?.predicted||pt.b?.predicted){
          ctx.fillStyle='rgba(255,185,90,.22)';
          ctx.fillRect(x-dx*.5,0,Math.max(2,dx),height);
        }
        if(pt.b?.segment&&pt.b.segment!==data.points[pt.k-data.start-1]?.b?.segment){
          ctx.fillStyle='#ff9477';ctx.fillRect(x-1,1,2,height-2);
        }
        if(pt.value===null){prev=null;continue}
        const y=height-5-pt.value*(height-12)/max;
        ctx.strokeStyle='#77e4d3';ctx.fillStyle='#77e4d3';ctx.lineWidth=1.8;
        if(prev){
          if(pt.b?.segment&&pt.b.segment!==data.points[pt.k-data.start-1]?.b?.segment){
            ctx.fillStyle='#ff9477';ctx.fillRect(x-2,y-2,4,4);
          }else{
            ctx.beginPath();ctx.moveTo(prev[0],prev[1]);ctx.lineTo(x,y);ctx.stroke();
          }
        }else{ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.fill()}
        prev=[x,y];
      }
      plot.title='그래프를 클릭하면 해당 시각으로 이동합니다.';
    }
    function tick(k){
      if(!pane.open||!data||k===last)return;
      last=k;
      const point=data.points[k-data.start];
      const tickTime=(drivePlayback.sourceSeq[k]-drivePlayback.sourceSeq[0])/36;
      cursor.hidden=!point;
      checkAhead(k,point);
      output.title='촬영 순간의 자차 좌표에서 비교합니다. 속도는 오른쪽과 전방이 양수입니다.';
      if(!point){
        output.textContent='선택한 차량의 관측 구간 밖입니다. 그래프에서 시각을 선택하세요.';
        return;
      }
      cursor.style.left=(data.end===data.start?50:(k-data.start)*100/(data.end-data.start))+'%';
      const {a,b,value}=point;
      const parts=['원본 '+number(tickTime)+'초 · #'+drivePlayback.sourceSeq[k]];
      const views=sources[k].get(active);
      parts.push(views?[...views].join(' + '):a?.predicted?'직접 관측 없음 · 순차 예측':'직접 관측 없음');
      if(a&&b){
        parts.push('위치 차이 '+number(value)+' m','방향 차이 '+degrees(a.capturePose[2],b.capturePose[2]).toFixed(1)+'°');
        if(data.dyn){
          if(b.segment)parts.push('새 관측 #'+active+'·'+(b.segment+1)+' · 이전 ID 연결 중단');
          if(b.relative){
            const rate=x=>(Math.abs(x)<.05?0:x).toFixed(1);
            parts.push('상대속도  횡 '+rate(b.relative[0])+' / 종 '+rate(b.relative[1])+' m/s');
          }
        }else if(Number.isFinite(a.speed)&&Number.isFinite(b.speed))
          parts.push('속력  순차 '+a.speed.toFixed(1)+' / 전체 '+b.speed.toFixed(1)+' m/s');
      }else if(a||b)parts.push(data.dyn?'한쪽만 추정됨':'이후 같은 ID 확인 안 됨');
      output.textContent=parts.join('    ·    ');
    }
    function jump(k){
      if(locked())return;
      stop();at(playbackTime(k));
    }
    list.onchange=()=>{select();if(data)jump(data.start)};
    pane.ontoggle=()=>{
      if(pane.open){select();tick(playbackIndex(frame))}
      if(!locked())update();
    };
    by('tracePeak').onclick=()=>{if(data)jump(data.peak)};
    plot.onclick=e=>{
      if(!data)return;
      const rect=plot.getBoundingClientRect();
      const fraction=Math.max(0,Math.min(1,(e.clientX-rect.left-2)/Math.max(1,rect.width-4)));
      jump(data.start+Math.round(fraction*(data.end-data.start)));
    };
    new ResizeObserver(paint).observe(scene);
    function finish(c,index,k){
      const zoom=by('traceZoom'),canvas=by('tracePair'),note=by('tracePairNote');
      const show=pane.open&&dynPair()&&compare.checked&&view.width===2*W&&by('vehicles').checked;
      zoom.hidden=!show;
      if(!show)return;
      const point=data?.points[k-data.start];
      const rows=point?[point.a,point.b]:[];
      const centres=rows.map(obj=>{
        if(!obj||(!predict.checked&&obj.predicted))return null;
        const loc=hasSourceCamera()?obj.capturePose:obj.pose;
        const p=world(loc[0],loc[1],obj.body.size[2]*.47,index).map((v,i)=>v-c.eye[i]);
        const d=dot(p,c.f);
        if(d<.5)return null;
        const x=W*.5+F*dot(p,c.r)/d,y=H*.5-F*dot(p,c.u)/d;
        if(x<0||y<0||x>=W||y>=H)return null;
        return [x,y,F*obj.body.size[2]/d];
      }).filter(Boolean);
      canvas.hidden=!centres.length;
      if(!centres.length){
        note.textContent=point?'이 시점의 화면에 선택 차량 중심이 보이지 않습니다. 시점을 바꾸거나 아래 그래프를 눌러 이동하세요.':'선택한 차량의 시간 구간으로 이동하면 확대됩니다.';
        return;
      }
      const mean=i=>centres.reduce((v,a)=>v+a[i],0)/centres.length;
      const scale=Math.max(1,Math.min(4,120/Math.max(1,mean(2)),540/(Math.abs(centres[0][0]-centres.at(-1)[0])+95)));
      const sw=Math.floor(W/scale),sh=Math.floor(canvas.height/scale);
      const sx=Math.round(Math.max(0,Math.min(W-sw,mean(0)-sw*.5)));
      const sy=Math.round(Math.max(0,Math.min(H-sh,mean(1)-sh*.52)));
      const ctx=canvas.getContext('2d');
      ctx.imageSmoothingEnabled=true;
      for(const x of [0,W]){
        for(const src of [view,ego])ctx.drawImage(src,x+sx,sy,sw,sh,x,0,W,canvas.height);
        ctx.fillStyle='#0b151cef';ctx.fillRect(x,0,159,32);
        ctx.font='bold 18px "Malgun Gothic",sans-serif';
        ctx.fillStyle=x?'#79e7d3':'#ffcb83';
        ctx.fillText(x?'자차 동역학':'이전 순차 추정',x+10,22);
      }
      ctx.fillStyle='#0b151c';ctx.fillRect(W-1,0,2,canvas.height);
      note.textContent='같은 위치를 '+scale.toFixed(1)+'배로 확대했습니다.  '+(point.b?.segment?'새 관측으로 분리된 구간입니다.':'');
    }
    function drawLabel(c,k,index,offset,row,kind){
      if(!pane.open)return;
      if(!data||data.dyn!==dynPair())select();
      tick(k);
      if(!by('vehicles').checked)return;
      const o=row.find(v=>v.id===active);
      if(!o)return;
      const p=world(o.pose[0],o.pose[1],o.body.size[2],index).map((v,i)=>v-c.eye[i]);
      const depth=dot(p,c.f);
      if(depth<=.5)return;
      const x=Math.round(W/2+F*dot(p,c.r)/depth),y=Math.round(H/2-F*dot(p,c.u)/depth);
      if(x<0||x>=W||y<-15||y>H)return;
      const text='#'+active+(o.segment?'·'+(o.segment+1):'')+(o.predicted?(kind==='offline'?'  보간':'  예측'):'');
      overlay.save();
      overlay.font='bold 13px "Malgun Gothic", sans-serif';
      const w=Math.ceil(overlay.measureText(text).width)+14;
      const l=offset+Math.max(1,Math.min(W-w-1,x-w/2)),top=Math.max(1,y-29);
      overlay.fillStyle='rgba(4,16,24,.9)';overlay.fillRect(l,top,w,22);
      overlay.fillStyle=o.predicted?'#ffc983':'#85ecda';overlay.fillRect(l,top+20,w,2);
      overlay.fillText(text,l+7,top+15);
      overlay.restore();
    }
    return {drawLabel,finish,refresh:select};
  }

  const selected=()=>frames && by('mode').value!=='handoffAB'?pick.value:'legacy';
  function modes(m){
    const value=selected();
    if(value==='legacy'||value==='raw'||!compare.checked||!by('vehicles').checked||
       compareFixed(m)||!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value))return null;
    if(value==='identity')return ['crossing','identity'];
    if(pathReview.owns(value))return pathReview.modes(value);
    if(value==='adaptive')return ['aligned','adaptive'];
    if(value==='stationary')return ['aligned','stationary'];
    if(value==='aligned')return ['continuity','aligned'];
    if(value==='continuity')return ['near','continuity'];
    if(value==='near')return ['stable','near'];
    if(value==='heading')return ['near','heading'];
    if(value==='stable')return ['dynamics','stable'];
    if(value==='dynamics')return ['causal','dynamics'];
    return value==='offline'?['causal','offline']:['raw','causal'];
  }
  function sync(m){
    if(!frames)return;
    const active=by('vehicles').checked,legacy=by('mode').value==='handoffAB';
    const choice=selected();
    by('photoStyle').textContent=by('simpleBodies').checked?'단순 차체 · 사진 끔':'사진 외형 · 미관측 면은 기본 재질';
    by('vehicleTrace').hidden=choice==='legacy'||tracked(choice)||!inspector;
    pick.disabled=!active||legacy;
    const canCompare=!legacy&&active&&(tracked(choice)||['dynamics','offline','causal'].includes(choice))&&
      !compareFixed(m)&&['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value);
    compare.disabled=!canCompare;
    if(!canCompare)compare.checked=false;
    by('endMotionReview').hidden=!(compare.checked&&choice==='dynamics');
    if(!compare.checked||choice!=='dynamics')by('traceZoom').hidden=true;
    by('motionCompareText').textContent=choice==='identity'?'가림과 이동 보정 전후 비교':choice==='crossing'?'차량 방향·위치 전후 비교':choice==='imm'?'차량 추적 전후 비교':choice==='world'?'정지·이동 보정 전후 비교':choice==='multi'?'6카메라 매칭 전후 비교':choice==='gap'?'깜빡임 전후 비교':choice==='kinematic'?'차량 흔들림 전후 비교':choice==='adaptive'?'기존 시간 제한과 나란히 비교':choice==='aligned'?'시각 보정 전 추적과 비교':
      choice==='stationary'?'순차 추적과 비교':choice==='continuity'?'차량 깜빡임 전후 비교':choice==='near'?'근거리 보정 전과 비교':choice==='heading'?'순차 추정과 비교':choice==='stable'?'기존 자차 동역학과 비교':choice==='dynamics'?'이전 순차 추정과 비교':choice==='offline'?'순차 추정과 비교':'기존 자동 추적과 비교';
    predict.disabled=pick.disabled||!(tracked(choice)||['dynamics','offline','causal'].includes(choice));
    stableVehicleUI.sync(tracked(choice)&&active,compare.checked);
    pathReview.sync(choice,active,compare.checked);
    by('handoffOn').disabled=choice!=='legacy'||legacy;
    by('motionHint').textContent=!active?'주변 차량 표시를 켜면 선택할 수 있어요.':legacy?'이전 궤적 연결을 비교하고 있어요.':
      {near:'같은 ID와 차체로 바퀴 접지점과 광각 가장자리의 위치를 보정해요.',heading:'이후 영상까지 참고해 후미등 후보를 확인해요. ID 표시를 켜면 화살표가 선택한 차의 앞머리를 가리켜요.',stable:'후방 YOLO26m, 나머지 5대 26n. 차체 확정 후 크기와 외형 유지',dynamics:'속도·헤딩·조향·가속도와 차량 관측을 함께 사용',raw:'이전 자동 추적기의 3D 관측만 표시',causal:'현재까지의 차량 관측으로 위치·속도·방향 추정',
       identity:predict.checked?'마스크와 색이 다시 확인되면 같은 ID로 이어요. 가려진 동안에는 이전 움직임으로 표시해요.':'직접 관측한 차량만 표시해요.',
       crossing:predict.checked?(compare.checked?'화살표는 차체 앞쪽, 선은 지난 이동 경로예요. 자차 전방이 0°이고 오른쪽이 양수예요.':'여러 관측으로 차체 방향을 추정하고 갑작스러운 위치 변화를 줄여요.'):'관측한 차량만 표시해요. 예측은 꺼져 있어요.',
       imm:predict.checked?'같은 차량에 정지·직진·선회 모델을 적용해요. 차량을 누르면 각 모델의 비중이 보여요.':'직접 관측한 차량만 보여요. 예측 표시는 꺼져 있어요.',
       world:predict.checked?'정지차는 월드 좌표에 고정하고 이동차는 속도·가속도·회전율을 반영해요. 양쪽은 같은 ID와 차체를 써요.':'보정 전후 모두 직접 관측한 차량만 보여요.',
      multi:predict.checked?'6대의 관측을 3D에서 연결해요. 이전과 현재의 번호가 다를 수 있어요.':'매칭한 차량의 직접 관측만 보여요.',
       gap:predict.checked?'지금까지의 관측으로 잠깐 놓친 차량을 이어서 표시해요.':'예측 차량을 숨겼어요. 표시 차이를 보려면 예측을 켜세요.',
       kinematic:predict.checked?'현재까지의 관측으로 정지와 이동을 비교해요. 비교 양쪽의 차량 ID와 표시 시점은 같아요.':'양쪽 모두 직접 관측한 차량만 보여요.',
       telemetry:'운동 보정 전과 같은 입력을 쓰는 비교 기준이에요.',
       adaptive:predict.checked?'차량별 존재 확률과 위치 오차 범위로 예측을 멈출 때를 정해요.':'새로 관측한 3D 위치만 표시해요.',
       aligned:predict.checked?'카메라 시각 보정 · 운동만으로 최대 56ms, 영상이나 경계 근거가 있으면 최대 167ms 예측해요.':'새로 관측한 3D 위치만 표시해요.',
       stationary:'이후 관측까지 사용한 별도 검토예요. 정지 가설이 채택된 차만 위치와 방향이 고정돼요.',
       continuity:predict.checked?'탐지가 비면 직전 궤적을 최대 0.11초 더 표시해요. 주황색 ID는 예측이에요.':'예측 표시를 켜면 연결한 차량이 보여요.',
       offline:'같은 ID의 이전·이후 관측을 함께 반영',legacy:'저장된 별도 연결 결과 포함'}[choice];
  }
  function prepare(data,raw,clock,hash,rig){
    if(!data||data.schema!==1||data.source!==hash||data.rig!==rig||data.fps!==clock.fps||
      !['seq','poses','sourcePoses','causal','offline'].every(n=>data[n]?.length===raw.length)||
      data.seq.some((s,k)=>s!==clock.sourceSeq[k])||['poses','sourcePoses'].some(n=>
        data[n].some((p,k)=>!p.slice(0,3).every((v,j)=>Math.abs(v-clock[n][k][j])<1e-6))))
        throw Error('차량 궤적의 캘리 또는 시각이 다릅니다.');
    const tracks=new Map(),base=raw.map((list,k)=>stabilizeVehicleBodies(list,tracks,k));
    const rows=kind=>data[kind].map((entries,k)=>{
      const seen=new Set();
      const result=entries.map(([id,ref,x,y,yaw,u,v,vx,vy,captureYaw=yaw,rx,ry,segment=0])=>{
        const source=base[ref]?.find(o=>o.id===id);
        if(!source||ref>k||seen.has(id)||![x,y,yaw,u,v].every(Number.isFinite))
          throw Error('차량 궤적 참조 오류');
        seen.add(id);
        if(kind==='dynamics'&&![rx,ry,captureYaw,vx,vy].every(Number.isFinite))throw Error('동역학 상태 오류');
        const camera=kind==='dynamics'?hw4RegisterCapture([u,v,captureYaw],k,clock):[u,v,captureYaw];
        return {...source,pose:[x,y,yaw],capturePose:camera,speed:Math.hypot(vx,vy),predicted:k!==ref,
                segment,relative:kind==='dynamics'?[rx,ry]:null};
      });
      if(!base[k].every(o=>seen.has(o.id)))throw Error('관측된 차량 누락');
      return result;
    });
    frames={raw:base,causal:rows('causal'),offline:rows('offline')};
    if(data.dynamics?.length===raw.length&&data.egoSignals?.length===raw.length){
      frames.dynamics=rows('dynamics');
      signals=data.egoSignals;
      if(data.forecastCheck?.length===raw.length)forecasts=data.forecastCheck;
      setupExamples();
    }else pick.querySelector('[value="dynamics"]').disabled=true;
    if(hasDynamics()&&window.hw4StableVehicles){
      try{
        frames.stable=stableVehicleUI.prepare(window.hw4StableVehicles,clock,rig,hash,raw);
        pick.prepend(new Option('후방 26m · 차체 고정과 운동 상태','stable'));
      }catch(error){console.warn('차량 비교 자료 확인 필요',error)}
      delete window.hw4StableVehicles;
    }
    if(frames.stable&&window.hw4NearVehicles){
      const db=window.hw4NearVehicles;
      try{
        const near=stableVehicleUI.prepare(db,clock,rig,hash,raw);
        if(near.some((rows,k)=>rows.length!==frames.stable[k].length||
          rows.some((o,j)=>o.id!==frames.stable[k][j].id||o.segment!==frames.stable[k][j].segment||
            o.predicted!==frames.stable[k][j].predicted)))throw Error('근거리 비교 차량 불일치');
        frames.heading=reviewedHeadings(near,db.reverseOffline);
        frames.near=near;
        pick.prepend(new Option(names.near+' · 순차 추정','near'),new Option(names.heading+' · 검토용','heading'));
        if(window.hw4Continuity){
          frames.continuity=withPredictions(window.hw4Continuity,db,near,clock);
          pick.prepend(new Option(names.continuity+' · 순차 추정','continuity'));
          by('continuityJump').hidden=false;
        }
      }catch(error){console.warn('근거리 자료 확인 필요',error)}
      delete window.hw4NearVehicles;
      delete window.hw4Continuity;
    }
    if(frames.continuity&&window.hw4AlignedVehicles){
      try{
        alignedReview.prepare(window.hw4AlignedVehicles,clock,rig,hash,raw,frames);
        if(frames.stationary)pick.prepend(new Option(names.stationary+' · 오프라인','stationary'));
        pick.prepend(new Option(names.aligned+' · 시각 보정','aligned'));
        if(frames.adaptive)pick.prepend(new Option(names.adaptive+' · 확률 기반','adaptive'));
      }catch(error){
        console.error('시각 보정 자료를 확인하세요.',error);
        delete frames.adaptive;delete frames.aligned;delete frames.stationary;
        by('motionBox').insertAdjacentText('afterbegin','시각 보정 자료 불일치 · 이전 추적으로 열었어요.');
      }
      delete window.hw4AlignedVehicles;
    }
    if(window.hw4MotionFit){
      try{
        pathReview.prepare(window.hw4MotionFit,clock,rig,hash,raw,frames);
        window.hw4Space?.prepare(window.hw4MotionFit);
        pick.prepend(new Option(names.kinematic+' · 현재까지 관측','kinematic'));
        if(frames.gap)pick.prepend(new Option(names.gap+' · 현재까지 관측','gap'));
        if(frames.multi)pick.prepend(new Option(names.multi+' · 현재까지 관측','multi'));
        if(frames.world)pick.prepend(new Option(names.world+(frames.imm?'':' · 최신'),'world'));
        if(frames.imm)pick.prepend(new Option(names.imm+(frames.crossing?'':' · 최신'),'imm'));
        if(frames.crossing)pick.prepend(new Option(names.crossing+(frames.identity?'':' · 최신'),'crossing'));
        if(frames.identity)pick.prepend(new Option(names.identity+' · 최신','identity'));
      }catch(error){
        console.error('운동 상태 보정 자료를 확인하세요.',error);
        by('motionBox').insertAdjacentText('afterbegin','운동 상태 자료 불일치 · 이전 추적으로 열었어요.');
      }
      delete window.hw4MotionFit;
      delete window.hw4GapReview;
      delete window.hw4MultiReview;
    }
    inspector=diagnostics(base,recordedImageTracks);
    by('motionBox').hidden=false;
    const q=new URLSearchParams(location.search);
    const requested=q.get('motion');
    pick.value=(Object.hasOwn(frames,requested)&&requested!=='telemetry')||requested==='legacy'?requested:frames.identity?'identity':frames.crossing?'crossing':frames.imm?'imm':frames.world?'world':frames.multi?'multi':frames.gap?'gap':frames.kinematic?'kinematic':frames.adaptive?'adaptive':frames.aligned?'aligned':frames.continuity?'continuity':frames.near?'near':frames.stable?'stable':hasDynamics()?'dynamics':'causal';
    if(frames.stable){
      const demo=by('photoTruck');
      demo.hidden=false;
      demo.onclick=()=>{
        if(locked())return;
        stop();
        by('vehicles').checked=true;
        by('simpleBodies').checked=false;
        by('fixedDiff').checked=false;
        compare.checked=false;
        by('stableLabels').checked=false;
        stableVehicleUI.focusNearest();
        if(!['gs','smooth','surfaceRoad','laneRoad','laneFusion','rightRoad'].includes(by('mode').value)){
          by('mode').value='rightRoad';
          by('mode').dispatchEvent(new Event('change',{bubbles:true}));
        }
        if(selected()==='legacy')pick.value='stable';
        by('sourceCamera').value='front';
        by('sourceCamera').dispatchEvent(new Event('change',{bubbles:true}));
        at(playbackTime(559));
      };
    }
    compare.checked=q.get('motionPair')==='on';
    predict.checked=q.get('predict')!=='off';
    for(const control of [pick,compare,predict])control.onchange=()=>{
      if(control===pick)stableVehicleUI.focusNearest();
      if(control===compare&&compare.checked&&['continuity','aligned','adaptive','kinematic','gap','multi','world','imm','crossing','identity'].includes(selected()))predict.checked=true;
      sync(mode);update();
    };
    sync(mode);
  }
  function renderTraffic(c,k,index,offset,m){
    if(offset===0)signalTick(k);
    const chosen=selected();
    if(chosen==='legacy')return false;
    const kind=modes(m)?.[offset>0?1:0]||chosen;
    let objects=frames[kind][k];
    if(!predict.checked)objects=objects.filter(o=>!o.predicted);
    if(hasSourceCamera())objects=objects.map(o=>o.capturePose?{...o,pose:o.capturePose}:o);
    trafficLayer.draw(c,index,offset,objects,!hasSourceCamera());
    if(tracked(kind))stableVehicleUI.draw(c,k,index,offset,objects);
    else if(inspector&&!tracked(selected()))inspector.drawLabel(c,k,index,offset,objects,kind);
    const extra=objects.reduce((n,o)=>n+Number(!!o.predicted),0);
    by('motionStatus').title='6개 카메라 전체 차량 수 · 화면 밖 차량 포함';
    if(!offset||!modes(m))by('motionStatus').textContent='';
    by('motionStatus').textContent+=by('vehicles').checked?
      (offset?' · ':'')+names[kind]+' '+objects.length+'대'+(extra?(kind==='offline'?' (보간 ':' (예측 ')+extra+')':''):'';
    by('liveStats').textContent=by('vehicles').checked?
        '전체 시야 기준 · 관측 '+(objects.length-extra)+'대 · 미관측 구간 '+extra+'대':'주변 차량 표시 꺼짐';
    return true;
  }
  function label(m){
    sync(m);
    const pair=modes(m);
    if(!pair){
      by('motionStatus').textContent='';
      return false;
    }
    by('gsLabel').textContent=pair[1]==='identity'?'이전 · 방향과 위치 연속 보정':pair[1]==='crossing'?'보정 전 · 기존 재투영과 IMM':pair[1]==='imm'?'보정 전 · 기존 정지 고정과 이동 예측':pair[1]==='world'?'보정 전 · 6카메라 공동 매칭':pair[1]==='multi'?'매칭 전 · 차량 표시 안정화':pair[1]==='gap'?'기존 · 운동 상태 보정':pair[1]==='kinematic'?'보정 전 · 차량별 동적 유지':pair[1]==='adaptive'?'기존 · 최대 56 / 167ms':pair[1]==='aligned'?'이전 · 짧은 미검출 연결':
      pair[1]==='stationary'?'순차 추적 · 현재까지 관측':pair[1]==='continuity'?'연결 전 · 기존 추적':names[pair[0]];
    by('photoLabel').textContent=pair[1]==='identity'?'현재 · 가림 대응과 이동 보정'+(predict.checked?'':' · 예측 끔'):pair[1]==='crossing'?'보정 후 · 방향과 위치 연속 보정'+(predict.checked?'':' · 예측 끔'):pair[1]==='imm'?'보정 후 · 재투영 검증과 IMM'+(predict.checked?'':' · 예측 끔'):pair[1]==='world'?'보정 후 · 정지 고정과 이동 예측'+(predict.checked?'':' · 예측 끔'):pair[1]==='multi'?'매칭 후 · 6카메라 3D 연결'+(predict.checked?'':' · 예측 끔'):pair[1]==='gap'?'현재 · 차량 표시 안정화'+(predict.checked?'':' · 예측 끔'):pair[1]==='kinematic'?'보정 후 · 정지와 이동 추정':pair[1]==='adaptive'?'차량별 동적 유지 · 존재 확률과 불확실성':pair[1]==='aligned'?'현재 · 카메라 시각과 궤적 보정':
      pair[1]==='stationary'?'오프라인 · 정지 가설 검토':pair[1]==='continuity'?'연결 후 · '+(predict.checked?'짧은 미검출 예측':'예측 표시 꺼짐'):names[pair[1]];
    by('gsLabel').hidden=by('photoLabel').hidden=false;
    return true;
  }
  function finish(c,index){
    window.hw4Space?.sync(playbackIndex(index));
    alignedReview.finish(c,index,playbackIndex(index));
    pathReview.finish(c,index,playbackIndex(index));
    if(inspector&&!tracked(selected()))inspector.finish(c,index,playbackIndex(index));
  }
  return {prepare,renderTraffic,label,modes,selected,finish};
})();
