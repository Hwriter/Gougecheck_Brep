import * as THREE from 'three';
import {TrackballControls} from '/static/vendor/TrackballControls.js?v=2';

const $ = id => document.getElementById(id);
let jobId=null, jobState=null, rows=[], selected=null, workLoaded=false, polling=null, synchronizing=false, commonGeneration=0;
const commonCache=new Map();
const views=['left','right'].map(id=>{
  const host=$(id), scene=new THREE.Scene(); scene.background=new THREE.Color(0xe8f1f6);
  scene.add(new THREE.HemisphereLight(0xffffff,0x8e9b9d,2));
  const light=new THREE.DirectionalLight(0xffffff,2);light.position.set(80,-70,120);scene.add(light);
  const camera=new THREE.OrthographicCamera(-50,50,50,-50,.01,100000);camera.up.set(0,0,1);camera.position.set(100,-120,100);
  const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));host.appendChild(renderer.domElement);
  const controls=new TrackballControls(camera,renderer.domElement);controls.rotateSpeed=3;controls.zoomSpeed=1.2;controls.panSpeed=1;controls.staticMoving=true;
  // This TrackballControls maps physical button numbers to fixed actions:
  // RIGHT is its pan action, MIDDLE its drag-to-zoom action.
  controls.mouseButtons={LEFT:0,MIDDLE:2,RIGHT:1};
  const work=new THREE.Group(), overlay=new THREE.Group(), allCommon=new THREE.Group();scene.add(work,overlay,allCommon);
  return {host,scene,camera,renderer,controls,work,overlay,allCommon,scale:50};
});
function resize(v){const w=v.host.clientWidth,h=v.host.clientHeight;if(!w||!h)return;v.renderer.setSize(w,h,false);const a=w/h;v.camera.left=-v.scale*a;v.camera.right=v.scale*a;v.camera.top=v.scale;v.camera.bottom=-v.scale;v.camera.updateProjectionMatrix();v.controls.handleResize();}
function dispose(group){while(group.children.length){const o=group.children[0];group.remove(o);o.traverse(x=>{x.geometry?.dispose();x.material?.dispose()})}}
function object(data,color,opacity=1){if(!data?.triangles?.length)return null;const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(data.vertices.flat(),3));g.setIndex(data.triangles.flat());g.computeVertexNormals();return new THREE.Mesh(g,new THREE.MeshPhongMaterial({color,transparent:opacity<1,opacity,side:THREE.DoubleSide,depthWrite:opacity===1}));}
function fit(){const box=new THREE.Box3();for(const v of views){box.expandByObject(v.work);box.expandByObject(v.overlay)}if(box.isEmpty())return;const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3()),radius=Math.max(size.length()/2,1);synchronizing=true;for(const v of views){v.scale=radius*1.35;v.camera.up.set(0,0,1);v.camera.position.copy(center).add(new THREE.Vector3(1,-1,1).normalize().multiplyScalar(radius*4));v.camera.near=.001;v.camera.far=Math.max(1000,radius*20);v.camera.zoom=1;v.controls.target.copy(center);v.camera.lookAt(center);resize(v);v.controls.update()}synchronizing=false}
function syncView(v){if(synchronizing||$('plane').checked)return;synchronizing=true;const other=views.find(x=>x!==v);other.camera.position.copy(v.camera.position);other.camera.up.copy(v.camera.up);other.camera.quaternion.copy(v.camera.quaternion);other.camera.zoom=v.camera.zoom;other.camera.near=v.camera.near;other.camera.far=v.camera.far;other.scale=v.scale;other.controls.target.copy(v.controls.target);resize(other);other.controls.update();synchronizing=false}
for(const v of views){v.controls.addEventListener('change',()=>{if($('sync').checked)syncView(v)});new ResizeObserver(()=>resize(v)).observe(v.host)}
$('sync').addEventListener('change',()=>{if($('sync').checked)syncView(views[0])});
for(const v of views){v.renderer.domElement.addEventListener('wheel',event=>{
  event.preventDefault();event.stopImmediatePropagation();
  const rect=v.renderer.domElement.getBoundingClientRect(), x=(event.clientX-rect.left)/rect.width*2-1, y=1-(event.clientY-rect.top)/rect.height*2;
  v.camera.updateMatrixWorld();const before=new THREE.Vector3(x,y,0).unproject(v.camera);
  v.camera.zoom=THREE.MathUtils.clamp(v.camera.zoom*Math.exp(-event.deltaY*.0015),.0001,100000);v.camera.updateProjectionMatrix();
  const after=new THREE.Vector3(x,y,0).unproject(v.camera), shift=before.sub(after);v.camera.position.add(shift);v.controls.target.add(shift);v.camera.updateMatrixWorld();v.controls.update();if($('sync').checked)syncView(v);
},{passive:false,capture:true})}
function focusObjects(objects){const box=new THREE.Box3();for(const obj of objects)if(obj)box.expandByObject(obj);if(box.isEmpty())return;const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3());const radius=Math.max(size.length()/2,.02);
  // In an orthographic camera, moving along the view axis does not change
  // magnification. Keep the whole workpiece in front of the near plane even
  // when the selected intersection is extremely small.
  const sceneBox=new THREE.Box3();for(const v of views){sceneBox.expandByObject(v.work);sceneBox.expandByObject(v.overlay);sceneBox.expandByObject(v.allCommon)}
  let sceneRadius=radius;if(!sceneBox.isEmpty()){const sphere=sceneBox.getBoundingSphere(new THREE.Sphere());sceneRadius=Math.max(radius,sphere.radius+sphere.center.distanceTo(center))}
  const distance=Math.max(sceneRadius*2+1,radius*4,1);
  synchronizing=true;for(const v of views){const dir=v.camera.position.clone().sub(v.controls.target).normalize();v.controls.target.copy(center);v.camera.position.copy(center).addScaledVector(dir,distance);v.camera.near=.001;v.camera.far=Math.max(1000,distance+sceneRadius*2+10);v.camera.zoom=1;v.scale=radius*1.8;v.camera.lookAt(center);resize(v);v.controls.update()}synchronizing=false;if($('sync').checked)syncView(views[0])}
function visibleRows(){const q=$('search').value.trim().toLowerCase(),filter=$('filter').value,threshold=Math.max(0,Number($('threshold').value)||0);return rows.filter(r=>(!q||(r.operation||'').toLowerCase().includes(q))&&(filter==='all'||(filter==='overlap'&&r.volume>1e-12)||(filter==='unknown'&&(r.status||'').startsWith('\u672a\u8ba1\u7b97')))&&(threshold===0||(r.width!=null&&Number.isFinite(Number(r.width))&&Number(r.width)>threshold)))}
async function refreshAllCommon(){const generation=++commonGeneration,group=views[1].allCommon;dispose(group);views[1].overlay.visible=!$('allCommon').checked;if(!$('allCommon').checked||!jobId)return;const ids=visibleRows().filter(r=>r.volume>1e-12).map(r=>r.id), missing=ids.filter(id=>!commonCache.has(id));try{for(let n=0;n<missing.length;n+=50){const part=missing.slice(n,n+50),data=await json(`/api/jobs/${jobId}/common-meshes`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:part})});if(generation!==commonGeneration)return;for(const item of data.meshes)commonCache.set(item.id,item.mesh)}if(generation!==commonGeneration)return;for(const id of ids){const obj=object(commonCache.get(id),0xd32c35);if(obj){obj.userData.id=id;group.add(obj)}}}catch(e){if(generation===commonGeneration)$('summary').textContent='\u52a0\u8f7d\u5168\u90e8\u91cd\u5408\u4f53\u5931\u8d25\uff1a'+e.message}}

function animate(){requestAnimationFrame(animate);for(const v of views){v.controls.update();v.renderer.render(v.scene,v.camera)}}animate();
async function json(url,options){const r=await fetch(url,options);
if(!r.headers.get('content-type')?.includes('json')){
  if(r.status===404&&url.endsWith('/projection'))throw Error('当前服务缺少投影接口，请重启 GGCheck_web');
  throw Error('服务响应异常 HTTP '+r.status);
}
const data=await r.json();if(!r.ok)throw Error(data.error||'请求失败');return data}
let treeMode=false, program=null;
const expanded=new Set();
function resultRow(row){
  const el=document.createElement('div');el.className='row'+(selected===row.id?' active':'');const title=document.createElement('strong');title.textContent=row.operation||'未命名工序';const badge=document.createElement('span');badge.className='badge';badge.textContent=row.status||'';title.appendChild(badge);const detail=document.createElement('small');detail.textContent=`${row.kind||'—'} · 原始行 ${row.lines||'—'} · 体积 ${row.volume==null?'—':Number(row.volume).toPrecision(6)} mm³ · 宽度 ${row.width==null?'—':Number(row.width).toPrecision(6)} mm`;el.append(title,detail);el.onclick=()=>selectRow(row.id);
  el.dataset.id=row.id;
  return el;
}
function renderTree(list,shown){
  const buckets=new Map();
  for(const row of shown){
    const key=String(row.operation_id??row.operation);
    if(!buckets.has(key)) buckets.set(key,[]);
    buckets.get(key).push(row);
  }
  function branch(node,key,depth){
    const id=String(node.operation_id);
    const items=node.operation_id!=null?buckets.get(id):null;
    if(items)buckets.delete(id);
    const children=(node.children||[]).map((n,i)=>branch(n,key+'/'+i,depth+1)).filter(Boolean);
    const count=children.reduce((n,c)=>n+c.count,items?.length||0);
    if(!count)return null;
    const box=document.createElement('details'), title=document.createElement('summary');
    const badge=document.createElement('span');
    badge.textContent=count;
    const label=document.createElement('b');
    label.textContent=node.name||items?.[0].operation||'工序组';
    label.title=label.textContent;
    if(items)box.className='operation';
    title.append(badge,label);
    box.append(title,...children.map(c=>c.box));
    const active=children.some(c=>c.active)||!!items?.some(r=>r.id===selected);
    let loaded=false;
    function populate(){
      if(items&&!loaded){loaded=true;for(const r of items){
          const leaf=resultRow(r);
          const lines=Array.isArray(r.lines)?r.lines.join(', '):r.lines;
          const width=r.width==null?'—':Number(r.width).toPrecision(6)+' mm';
          leaf.title=leaf.textContent;
          leaf.querySelector('strong').firstChild.textContent=(lines?'行 '+lines:'结果 '+(r.id+1))+' · '+(r.kind||'');
          leaf.querySelector('small').textContent='宽度 '+width;
          box.append(leaf);
        }}
    }
    box.open=active||expanded.has(key)||(!depth&&!items);
    if(box.open)populate();
    box.ontoggle=()=>{
      if(!box.isConnected)return;
      if(box.open){expanded.add(key);populate()}else expanded.delete(key);
    };
    return {box,count,active};
  }
  const root=program&&branch(program,'root',0);
  if(root)list.append(root.box);
  for(const [id,items] of buckets)list.append(branch({operation_id:id,name:items[0].operation},'op:'+id,1).box);
}
function renderRows(locate=false){
  const shown=visibleRows(),list=$('results');
  const missing=rows.filter(r=>r.volume>1e-12&&r.width==null).length;
  $('count').textContent=shown.length+' / '+rows.length+(missing?' · 宽度未计算 '+missing:'');
  list.replaceChildren();
  if(treeMode)renderTree(list,shown);
  else for(const row of shown)list.append(resultRow(row));
  if(!shown.length)list.innerHTML='<div class="empty">没有符合条件的结果。</div>';
  if(locate)list.querySelector('.active')?.scrollIntoView({block:'nearest'});
}
for(const mode of ['tree','flat'])$(mode).onclick=()=>{
  treeMode=mode==='tree';
  $('tree').setAttribute('aria-pressed',String(treeMode));
  $('flat').setAttribute('aria-pressed',String(!treeMode));
  if(rows.length)renderRows(true);
};
const canvas=views[1].renderer.domElement;
let press=null;
canvas.addEventListener('pointerdown',e=>{
  press=e.button===0?{x:e.clientX,y:e.clientY,id:e.pointerId}:null;
});
canvas.addEventListener('pointermove',e=>{
  if(press&&Math.hypot(e.clientX-press.x,e.clientY-press.y)>4)press=null;
});
canvas.addEventListener('pointercancel',()=>press=null);
canvas.addEventListener('pointerup',e=>{
  const start=press;press=null;
  if(!start||start.id!==e.pointerId||Math.hypot(e.clientX-start.x,e.clientY-start.y)>4)return;
  const v=views[1],rect=canvas.getBoundingClientRect(),ray=new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(2*(e.clientX-rect.left)/rect.width-1,1-2*(e.clientY-rect.top)/rect.height),v.camera);
  const group=$('allCommon').checked?v.allCommon:v.overlay;
  const hit=ray.intersectObjects(group.children,false)[0];
  if(hit)selectRow(hit.object.userData.id,false);
});
async function selectRow(id,focus=true){const job=jobId;selected=id;renderRows(true);loadPlot();try{const data=await json(`/api/jobs/${jobId}/results/${id}`);if(job!==jobId||selected!==id)return;views.forEach(v=>dispose(v.overlay));const sweep=object(data.sweep,0x2375bd,.65);if(sweep)views[0].overlay.add(sweep);const common=object(data.common,0xd32c35);if(common){common.userData.id=id;views[1].overlay.add(common)};for(const line of data.paths){if(line.length<2)continue;const g=new THREE.BufferGeometry().setFromPoints(line.map(p=>new THREE.Vector3(...p)));views[0].overlay.add(new THREE.Line(g,new THREE.LineBasicMaterial({color:0xe93d2f}))) }views[1].overlay.visible=!$('allCommon').checked;if(focus)focusObjects([plane.checked ? (sweep||common||views[0].overlay) : (common||sweep||views[0].overlay)])}catch(e){$('summary').textContent='结果显示失败：'+e.message}}
async function loadWork(){if(workLoaded)return;const data=await json(`/api/jobs/${jobId}/work`);for(const v of views){dispose(v.work);for(const m of data.meshes){const o=object(m,0x91a4b1,.35);if(o)v.work.add(o)}v.work.visible=(v===views[0]||$('work').checked)}workLoaded=true;fit()}
function updateProgress(d){const panel=$('progressPanel'),bar=$('progressBar'),text=$('progressText');panel.style.display='block';if(d.state==='done'){bar.value=100;text.textContent='\u5de5\u5e8f\u8fdb\u5ea6 100%';return}if(d.state==='error'||d.state==='cancelled'){bar.removeAttribute('value');text.textContent=d.state==='cancelled'?'\u5df2\u53d6\u6d88':'\u68c0\u6d4b\u5931\u8d25';return}if(!d.total_operations||d.state!=='detecting'){bar.removeAttribute('value');text.textContent=d.state==='queued'?'\u6392\u961f\u4e2d':'\u6b63\u5728\u8bfb\u53d6 PRT \u548c BRep';return}const complete=Math.min(d.total_operations,Math.max(0,d.completed_operations||0)),partial=d.total_motions>0?Math.min(1,Math.max(0,d.current_motion/d.total_motions)):0;const percent=Math.min(99.9,(complete+partial)*100/d.total_operations);bar.value=percent;text.textContent=`\u5de5\u5e8f\u8fdb\u5ea6 ${percent.toFixed(1)}% \u00b7 ${complete} / ${d.total_operations} \u9053\u5de5\u5e8f`+(d.total_motions?` \u00b7 \u5f53\u524d ${d.current_motion} / ${d.total_motions} \u6761`:'')+' \u00b7 \u975e\u5269\u4f59\u65f6\u95f4\u4f30\u8ba1'}
async function poll(){try{const d=await json(`/api/jobs/${jobId}`);jobState=d.state;updateProgress(d);$('status').textContent=d.message||d.state;if(d.total_operations)$('summary').textContent=`工序 ${d.completed_operations||0} / ${d.total_operations} · ${d.message}`;if(!workLoaded&&(d.state==='detecting'||d.state==='done'))await loadWork();if(d.state==='done'){clearInterval(polling);program=d.tree;rows=d.rows;const positives=rows.filter(r=>r.volume>1e-12).length,unknown=rows.filter(r=>(r.status||'').startsWith('未计算')).length;$('summary').textContent=`完成 ${d.total_operations} 道工序，${rows.length} 条结果；有重合体 ${positives} 条，未计算 ${unknown} 条。检测耗时 ${(d.duration/60).toFixed(2)} 分钟。`;renderRows();const first=visibleRows().find(r=>r.volume>1e-12);if(first)selectRow(first.id);if($('allCommon').checked)refreshAllCommon()}else if(d.state==='cancelled'){clearInterval(polling);$('summary').textContent='\u68c0\u6d4b\u5df2\u53d6\u6d88'}else if(d.state==='error'){clearInterval(polling);$('summary').textContent='读取或检测失败';const pre=document.createElement('pre');pre.textContent=d.error||d.message;$('results').replaceChildren(pre)}}catch(e){clearInterval(polling);$('status').textContent='请求失败';$('summary').textContent=e.message}}
$('file').onchange=async e=>{const file=e.target.files[0];if(!file)return;cancelCurrent();clearInterval(polling);jobId=null;jobState=null;$('progressPanel').style.display='none';program=null;expanded.clear();rows=[];selected=null;loadPlot();workLoaded=false;commonGeneration++;commonCache.clear();views.forEach(v=>{dispose(v.work);dispose(v.overlay);dispose(v.allCommon)});$('results').replaceChildren();$('count').textContent='';$('filename').textContent=file.name;$('status').textContent='正在上传';try{const form=new FormData();form.append('file',file);if($('force').checked)form.append('force','1');const d=await json('/api/jobs',{method:'POST',body:form});jobId=d.id;jobState=d.state||'queued';polling=setInterval(poll,1500);await poll()}catch(err){$('status').textContent='上传失败';$('summary').textContent=err.message}e.target.value=''};
function filterChanged(){if(!visibleRows().some(r=>r.id===selected)){selected=null;loadPlot();views.forEach(v=>dispose(v.overlay))}renderRows();refreshAllCommon()}$('search').oninput=filterChanged;$('filter').onchange=filterChanged;$('threshold').oninput=filterChanged;$('allCommon').onchange=refreshAllCommon;$('fit').onclick=()=>plane.checked?framePlot(false):fit();$('work').onchange=()=>views[1].work.visible=$('work').checked;

function cancelCurrent(){if(jobId&&!['done','error','cancelled'].includes(jobState))navigator.sendBeacon(`/api/jobs/${jobId}/cancel`)}
window.addEventListener('pagehide',cancelCurrent);

const plane=$('plane'), plot=$('plot'), locate=$('locate');
const caption=$('right').querySelector('.caption'), ctx=plot.getContext('2d');
let projection=null, requestId=0, cx=0, cy=0, pixels=1, drag=null;
function drawPlot(){
  if(!plane.checked)return;
  const w=plot.clientWidth,h=plot.clientHeight,d=devicePixelRatio||1;
  if(plot.width!==Math.round(w*d)||plot.height!==Math.round(h*d)){
    plot.width=Math.round(w*d);plot.height=Math.round(h*d);
  }
  ctx.setTransform(d,0,0,d,0,0);
  ctx.clearRect(0,0,w,h);
  if(!projection)return;
  function stroke(lines,color,width){
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
    for(const line of lines)line.forEach(([x,y],i)=>{
      const u=w/2+(x-cx)*pixels,v=h/2-(y-cy)*pixels;
      if(i)ctx.lineTo(u,v);else ctx.moveTo(u,v);
    });
    ctx.stroke();
  }
  stroke([projection.path],'#235fd5',1.6);
  stroke(projection.edges,'#078447',2);
  stroke(projection.projected,'#e33530',2);
  stroke([projection.measure],'#ffa900',3);
}
function framePlot(focus){
  if(!projection)return;
  let l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
  const lines=focus?[]:[...projection.projected,...projection.edges,projection.path];
  for(const line of [...lines,projection.measure])for(const [x,y] of line){
    l=Math.min(l,x);r=Math.max(r,x);b=Math.min(b,y);t=Math.max(t,y);
  }
  cx=(l+r)/2;cy=(b+t)/2;
  pixels=Math.min(plot.clientWidth/Math.max(r-l,1e-7),plot.clientHeight/Math.max(t-b,1e-7))*(focus ? .26 : .8);
  drawPlot();
}
async function loadPlot(){
  const token=++requestId;
  projection=null;
  if(!plane.checked)return;
  drawPlot();
  if(selected==null){caption.textContent='请选择有重合体的检测结果';return}
  caption.textContent='正在计算 BRep 投影…';
  try{
    const data=await json('/api/jobs/'+jobId+'/results/'+selected+'/projection');
    if(token!==requestId)return;
    projection=data;
    caption.textContent='二维投影 · 宽度估算 '+data.value.toPrecision(8)+' mm';
    framePlot(locate.checked);
  }catch(e){if(token===requestId)caption.textContent='投影不可用 · '+e.message}
}
plane.onchange=()=>{
  const on=plane.checked;
  for(const id of ['sync','allCommon','work'])$(id).disabled=on;
  locate.disabled=!on;
  plot.hidden=$('legend').hidden=!on;
  canvas.hidden=on;
  views[1].controls.enabled=!on;
  drag=null;
  if(!on){
    caption.textContent='工件 · 重合体';
    resize(views[1]);
    if($('sync').checked)syncView(views[0]);
  }
  loadPlot();
};
locate.onchange=()=>framePlot(locate.checked);
new ResizeObserver(drawPlot).observe(plot);
plot.onwheel=e=>{
  e.preventDefault();
  const x=e.offsetX-plot.clientWidth/2,y=plot.clientHeight/2-e.offsetY;
  const next=Math.max(1e-5,Math.min(1e12,pixels*Math.exp(-e.deltaY*.0015)));
  cx+=x*(1/pixels-1/next);cy+=y*(1/pixels-1/next);
  pixels=next;drawPlot();
};
plot.onpointerdown=e=>{
  if(e.button!==1)return;
  e.preventDefault();plot.setPointerCapture(e.pointerId);
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,cx,cy};
};
plot.onpointermove=e=>{
  if(drag?.id!==e.pointerId)return;
  cx=drag.cx-(e.clientX-drag.x)/pixels;cy=drag.cy+(e.clientY-drag.y)/pixels;
  drawPlot();
};
plot.onlostpointercapture=()=>drag=null;
