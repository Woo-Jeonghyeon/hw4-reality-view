// A world-space road pass. Each texel carries a separate, exact availability
// frame. Decode the four timestamps BEFORE interpolation, including at page edges.
const vergeOverlapShader=`
  uniform sampler2D grassImage,grassClock;
  uniform int grassFrame;
  uniform ivec4 grassShape;
  uniform vec4 grassAxes;
  uniform vec2 grassOrigin;
  uniform float grassStep;
  vec4 grassAt(ivec2 p){
    int page=p.y/grassShape.z;
    ivec2 uv=p+ivec2(page*grassShape.x,-page*grassShape.z);
    vec3 mark=texelFetch(grassClock,uv,0).rgb;
    ivec2 timeBytes=ivec2(round(mark.rg*255.));
    int ready=timeBytes.x+timeBytes.y*256;
    if(ready<1||ready>grassFrame)return vec4(0.);
    float weight=mark.b*smoothstep(0.,3.,float(grassFrame+1-ready));
    return vec4(texelFetch(grassImage,uv,0).rgb*weight,weight);
  }
  vec3 resolveGrass(vec2 world,vec3 atlas){
    if(grassFrame==0)return atlas;
    vec2 q=(vec2(dot(world,grassAxes.xy),dot(world,grassAxes.zw))-grassOrigin)/grassStep;
    if(any(lessThan(q,vec2(0.)))||any(greaterThanEqual(q,vec2(grassShape.xy-1))))return atlas;
    ivec2 p=ivec2(floor(q));
    vec2 t=fract(q);
    vec4 support=mix(mix(grassAt(p),grassAt(p+ivec2(1,0)),t.x),
                     mix(grassAt(p+ivec2(0,1)),grassAt(p+ivec2(1,1)),t.x),t.y);
    if(support.a<.002)return atlas;
    vec3 observed=support.rgb/support.a;
    float excess=dot(atlas-observed,vec3(.299,.587,.114));
    return mix(atlas,observed,support.a*smoothstep(.035,.11,excess));
  }`;

async function loadNearLane(right=false,sidewalk=false,approved=false){
  const folder='fixed_calibration/'+(approved?'approved_priority/':'joint_fit/');
  const asset=sidewalk?'right_sidewalk.js?v=overlap-1':right?'right_road_photos.js':'near_lane_photos.js';
  await script(folder+asset);
  const info=approved?(right?window.approvedRightRoadPhotos:window.approvedNearLanePhotos)
                     :sidewalk?window.rightSidewalk:right?window.rightRoadPhotos:window.nearLanePhotos;
  if(approved&&info?.sha256!==window.hw4FixedRoad.sha256)throw Error('새 캘리와 차선 사진이 일치하지 않습니다.');
  const levels=info.levels??1;
  if((right&&levels!==3)||(!right&&levels!==1))throw Error('사진 노면 단계가 다릅니다.');
  if(info.frames!==playFrames || info.first!==drivePlayback.sourceSeq[0] ||
     info.last!==drivePlayback.sourceSeq[playFrames-1])throw Error('근거리 노면과 원본 촬영 구간이 다릅니다.');
  const keys=sidewalk?['image','clock','grassImage','grassClock']:['image','clock'];
  const maps=await Promise.all(keys.map(async key=>{
    const im=new Image();im.src='data:image/png;base64,'+info[key];await im.decode();
    if(im.width!==info.shape[0]*info.shape[3]*levels||im.height!==info.shape[2])throw Error('관측 노면 크기 오류');
    delete info[key];
    const texture=gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,texture);
    const previous=gl.getParameter(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,im);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,previous);
    for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST);
    for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
    return texture;
  }));
  let flowTexture;
  if(sidewalk){
    const loc=name=>gl.getUniformLocation(photo.program,name);
    gl.useProgram(photo.program);
    gl.uniform4iv(loc('grassShape'),info.shape);
    gl.uniform4fv(loc('grassAxes'),info.axes);
    gl.uniform2fv(loc('grassOrigin'),info.origin);
    gl.uniform1f(loc('grassStep'),info.step);
    photo.grassTextures=maps.slice(2);
    const rows=Math.ceil(info.shape[1]/256),height=new Float32Array(256*rows);
    if(info.height_mm.length!==info.shape[1])throw Error('보도 높이와 사진 길이가 다릅니다.');
    height.set(info.height_mm.map(mm=>mm*.001));
    flowTexture=gl.createTexture();
    gl.activeTexture(gl.TEXTURE7);const old=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,flowTexture);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.R32F,256,rows,0,gl.RED,gl.FLOAT,height);
    for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D,old);gl.activeTexture(gl.TEXTURE0);
  }
  if(right){
    const rows=Math.ceil(info.shape[1]/256)*2;
    const bytes=Uint8Array.from(atob(info.flow),v=>v.charCodeAt(0));
    if(bytes.length!==256*rows*16)throw Error('오른쪽 실선 연결 데이터 크기 오류');
    delete info.flow;
    flowTexture=gl.createTexture();
    gl.activeTexture(gl.TEXTURE7);const old=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,flowTexture);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,256,rows,0,gl.RGBA,gl.FLOAT,new Float32Array(bytes.buffer));
    for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D,old);gl.activeTexture(gl.TEXTURE0);
  }
  let elevationTexture,loading;
  async function loadHeight(){
    const name=sidewalk?'right_verge_height':'right_lane_height';
    await script(folder+name+'.js?v=geometry1');
    const data=approved?window.approvedRightLaneHeight:sidewalk?window.rightVergeHeight:window.rightLaneHeight;
    if(approved&&data?.sha256!==window.hw4FixedRoad.sha256)throw Error('새 캘리와 높이 지도가 일치하지 않습니다.');
    if(!data||data.shape.join()!==info.shape.join())throw Error('높이 지도와 사진 크기가 다릅니다.');
    const im=new Image();im.src='data:image/png;base64,'+data.packed;await im.decode();
    if(im.width!==info.shape[0]*info.shape[3]*levels||im.height!==info.shape[2])throw Error('높이 텍스처 크기 오류');
    elevationTexture=gl.createTexture();
    gl.activeTexture(gl.TEXTURE8);const prev=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,elevationTexture);
    const old=gl.getParameter(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,im);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,old);
    for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST);
    gl.bindTexture(gl.TEXTURE_2D,prev);gl.activeTexture(gl.TEXTURE0);
  }
  const pass=program(`#version 300 es
    void main(){
      vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      gl_Position=vec4(p*2.-1.,0.,1.);
    }`,`#version 300 es
    precision highp float;
    precision highp int;
    uniform vec3 eye;
    uniform mat3 axes;
    uniform float focal,maskScale,panelX,metres;
    uniform vec2 resolution,origin;
    uniform vec4 layoutAxes;
    uniform ivec4 shape;
    uniform int now;
    uniform sampler2D rgbMap,stampMap,foreground;
    uniform highp sampler2D flowMap;
    uniform highp sampler2D altitude;
    uniform bool useHeight;
    out vec4 color;
    // Select height only from an already visible photograph. An unknown
    // cell keeps the original projection. Support is independent of z=0.
    float elevationAt(ivec2 p){
      int page=p.y/shape.z;
      float h=0.,left=1.;
      for(int level=${levels-1};level>=0;--level){
        ivec2 uv=p+ivec2((page+level*shape.w)*shape.x,-page*shape.z);
        ivec3 rgb=ivec3(round(texelFetch(altitude,uv,0).rgb*255.));
        ivec3 mark=ivec3(round(texelFetch(stampMap,uv,0).rgb*255.));
        int start=mark.r+256*mark.g;
        if(start<1||start>now)continue;
        float a=left*(float(mark.b)/255.)*smoothstep(0.,${right?'4.':'2.'},float(now+1-start));
        ${sidewalk?`
        int tick=rgb.g*256+rgb.b;
        if(tick>0&&tick<=now) h+=a*float(rgb.r-128)*.001;`:`
        int v=rgb.r+rgb.g*256;
        if(rgb.b>0) h+=a*float(v>=32768?v-65536:v)*.0001;`}
        left-=a;
        if(left<=.001)break;
      }
      return h;
    }
    float photoHeight(vec2 q){
      if(any(lessThan(q,vec2(0.)))||any(greaterThanEqual(q,vec2(shape.xy-1))))return 0.;
      ivec2 p=ivec2(floor(q));vec2 t=fract(q);
      return mix(mix(elevationAt(p),elevationAt(p+ivec2(1,0)),t.x),
                 mix(elevationAt(p+ivec2(0,1)),elevationAt(p+ivec2(1,1)),t.x),t.y);
    }
    vec4 sourceCell(ivec2 p,int level){
      int page=p.y/shape.z;
      ivec2 uv=p+ivec2((page+level*shape.w)*shape.x,-page*shape.z);
      vec3 mark=texelFetch(stampMap,uv,0).rgb;
      ivec2 timeBytes=ivec2(round(mark.rg*255.));
      int start=timeBytes.x+timeBytes.y*256;
      if(start<1||start>now)return vec4(0.);
      float a=mark.b*smoothstep(0.,${right?'4.':'2.'},float(now+1-start));
      return vec4(texelFetch(rgbMap,uv,0).rgb*a,a);
    }
    vec3 offsets(vec2 q){
      vec3 dx=vec3(0.);
      int row=int(round(q.y)),rows=(shape.y+255)/256;
      for(int i=1;i>=0;--i){
        vec4 link=texelFetch(flowMap,ivec2(row%256,row/256+rows*i),0);
        float age=float(now+1)-link.z;
        if(link.w==0.||age<=0.)continue;
        if(age>=4.)break;
        float alpha=smoothstep(0.,4.,age);
        float distanceToMark=abs(q.x-link.x+(1.-alpha)*link.y)*metres;
        float shift=link.y*(1.-smoothstep(.24,.94,distanceToMark));
        dx[i+1]=(1.-alpha)*shift;
        dx[i]=-alpha*shift;
        if(i==1)dx.x=dx.y;
        break;
      }
      return dx;
    }
    vec4 readCell(ivec2 p,vec3 dx){
      vec4 v=vec4(0.);
      for(int level=${levels-1};level>=0;--level){
        float delta=dx[level];
        vec4 source;
        if(abs(delta)<.01)source=sourceCell(p,level);
        else{
          float x=clamp(float(p.x)+delta,0.,float(shape.x-2));
          source=mix(sourceCell(ivec2(int(floor(x)),p.y),level),
                     sourceCell(ivec2(int(floor(x))+1,p.y),level),fract(x));
        }
        v+=source*(1.-v.a);
        if(v.a>=.999)break;
      }
      return v;
    }
    void main(){
      vec2 px=gl_FragCoord.xy-vec2(panelX,0.);
      vec3 ray=transpose(axes)*vec3((px-resolution*.5)/focal,1.);
      if(ray.z>=-.0001)discard;
      vec2 xy=eye.xy-ray.xy*(eye.z/ray.z);
      ${sidewalk ? `for(int it=0;it<2;++it){
        int row=clamp(int(round((dot(xy,layoutAxes.zw)-origin.y)/metres)),0,shape.y-1);
        float height=texelFetch(flowMap,ivec2(row%256,row/256),0).r;
        xy=eye.xy+ray.xy*((height-eye.z)/ray.z);
      }` : ''}
      vec2 q=(vec2(dot(xy,layoutAxes.xy),dot(xy,layoutAxes.zw))-origin)/metres;
      if(useHeight){
        float z=photoHeight(q);
        if(abs(z)>.00005){
          // First-order inverse projection of the fixed atlas. Fade changes
          // without support at the destination instead of sampling empty pixels.
          vec2 gradient=vec2(dot(ray.xy,layoutAxes.xy),dot(ray.xy,layoutAxes.zw))/(metres*ray.z);
          float endZ=photoHeight(q+gradient*z);
          if(endZ*z>0.)q+=gradient*sign(z)*min(abs(z),abs(endZ));
        }
      }
      if(any(lessThan(q,vec2(0.)))||any(greaterThanEqual(q,vec2(shape.xy-1))))discard;
      vec2 t=fract(q);
      ivec2 p=ivec2(floor(q));
      vec3 dx=${right?'offsets(q)':'vec3(0.)'};
      vec4 v=mix(mix(readCell(p,dx),readCell(p+ivec2(1,0),dx),t.x),
                 mix(readCell(p+ivec2(0,1),dx),readCell(p+ivec2(1,1),dx),t.x),t.y);
      if(v.a<.002)discard;
      float mask=texelFetch(foreground,ivec2(px*maskScale),0).a;
      color=vec4(v.rgb/v.a,v.a*(1.-mask));
    }`);
  const u=k=>gl.getUniformLocation(pass.program,k);
  gl.useProgram(pass.program);
  gl.uniform1i(u('rgbMap'),0);gl.uniform1i(u('stampMap'),1);gl.uniform1i(u('foreground'),3);
  if(right||sidewalk)gl.uniform1i(u('flowMap'),7);
  gl.uniform4iv(u('shape'),info.shape);gl.uniform2fv(u('origin'),info.origin);
  gl.uniform4fv(u('layoutAxes'),info.axes);gl.uniform1f(u('metres'),info.step);
  const now=u('now'),panel=u('panelX'),mask=u('maskScale');
  const use=u('useHeight'),alt=u('altitude');
  function draw(c,index,offset,scale,correct=false){
    gl.bindVertexArray(null);uniforms(pass,c,index);
    if(correct&&!elevationTexture)throw Error('높이 지도 미준비');
    gl.uniform1i(use,correct?1:0);gl.uniform1i(alt,correct?8:0);
    let old8;
    if(correct){
      gl.activeTexture(gl.TEXTURE8);old8=gl.getParameter(gl.TEXTURE_BINDING_2D);
      gl.bindTexture(gl.TEXTURE_2D,elevationTexture);
    }
    gl.uniform1i(now,playbackIndex(index)+1);
    gl.uniform1f(panel,offset);gl.uniform1f(mask,scale);
    let old7;
    if(right||sidewalk){
      gl.activeTexture(gl.TEXTURE7);old7=gl.getParameter(gl.TEXTURE_BINDING_2D);
      gl.bindTexture(gl.TEXTURE_2D,flowTexture);
    }
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,maps[0]);
    gl.activeTexture(gl.TEXTURE1);const old=gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D,maps[1]);gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES,0,3);
    gl.bindTexture(gl.TEXTURE_2D,old);
    if(right||sidewalk){gl.activeTexture(gl.TEXTURE7);gl.bindTexture(gl.TEXTURE_2D,old7)}
    if(correct){gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D,old8)}
    gl.activeTexture(gl.TEXTURE0);
  }
  draw.prepareHeight=()=>loading??=loadHeight();
  return draw;
}
