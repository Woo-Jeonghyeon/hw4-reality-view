/* A version of the same registered Gaussian buffer, including the ground.
 * No extra draw, procedural objects or changes to the photo atlas.
 * XOR is reversible and lets the original joint fits stay available offline.
 */
function makeBoundaryModel(load) {
  let loading, delta, active=false, checked=false;
  const hex=async data=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),
                             x=>x.toString(16).padStart(2,'0')).join('');
  function invert(scene) {
    const dst=new Uint32Array(scene);
    for(let i=0;i<dst.length;i++)dst[i]^=delta[i];
  }
  async function prepare(){
    if(!loading)loading=(async()=>{
      await load('fixed_calibration/joint_fit/joint_boundary.js');
      const d=window.hw4JointBoundary;
      if(!d||d.stride!==28||!Number.isSafeInteger(d.count)||d.count<=0)
        throw Error('경계 공동 최적화 파일을 읽을 수 없습니다.');
      const zip=atob(d.packed);
      delete d.packed;
      const src=new Uint8Array(zip.length);
      for(let j=0;j<zip.length;j++)src[j]=zip.charCodeAt(j);
      const buf=await new Response(new Blob([src]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      if(buf.byteLength!==d.stride*d.count)throw Error('경계 모델 크기 오류');
      delta=new Uint32Array(buf);
    })();
    return loading;
  }
  async function set(scene,on){
    if(active===on)return;
    if(on){
      await prepare();
      const fg=window.finalGround, d=window.hw4JointBoundary;
      if(fg.calibration!==d.calibration||d.source!==window.hw4JointRefined?.sha256||
         fg.count!==d.count||scene.byteLength!==d.count*d.stride)
        throw Error('경계 모델과 기준 장면이 다릅니다.');
      if(!checked&&await hex(scene)!==d.before)
        throw Error('기존 공동 학습본 또는 등록된 지면을 확인해 주세요.');
      invert(scene);
      try{
        if(!checked&&await hex(scene)!==d.after)throw Error('경계 모델이 손상되었습니다.');
        checked=true;
      }catch(error){invert(scene);throw error}
    }else invert(scene);
    active=on;
  }
  return {prepare,set,get active(){return active}};
}
