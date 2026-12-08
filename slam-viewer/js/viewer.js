import * as THREE from "three";
import { OrbitControls } from "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const translations = {
  zh: {
    "header.title":"SLAM 运动可视化平台","header.back":"返回主页 ↗",
    "scene.title":"点云地图与运动轨迹","scene.reset":"重置视角","scene.follow":"跟随设备","scene.map":"累计点云地图","scene.scan":"当前扫描","scene.path":"运动轨迹","scene.frame":"帧","scene.points":"已加载点数","scene.frameId":"坐标系","scene.mouse":"鼠标拖动旋转 · 滚轮缩放 · 右键平移",
    "data.title":"数据集","data.load":"加载数据集","data.note":"真实数据：运行 ROS 转换脚本，将结果导出到 slam-viewer/data/session/，然后重新部署网站。","data.algorithm":"算法","data.frames":"扫描帧数","data.duration":"时长",
    "play.title":"运动回放","play.speed":"播放速度","pose.title":"当前位姿","pose.attitude":"姿态角（ZYX 欧拉角）",
    "layers.title":"显示图层","layers.map":"累计点云地图","layers.scan":"当前帧点云","layers.path":"完整运动轨迹","layers.device":"设备坐标系与方向",
    "footer.disclaimer":"示例数据为模拟数据；真实回放请导入 FAST-LIO2 ROS Bag 转换结果。","status.loading":"正在加载数据集…","status.ready":"数据集加载完成","status.error":"数据集加载失败","status.playing":"播放中","status.paused":"已暂停","status.end":"播放结束","toast.loaded":"数据集已加载","toast.demo":"当前显示模拟数据，不是真实测量结果。","toast.fetchError":"无法加载数据，请检查路径和文件部署。","toast.frameError":"点云帧读取失败。"
  },
  en: {
    "header.title":"SLAM Motion Visualization","header.back":"Back to home ↗",
    "scene.title":"Point Cloud Map & Trajectory","scene.reset":"Reset view","scene.follow":"Follow sensor","scene.map":"Accumulated map","scene.scan":"Current scan","scene.path":"Trajectory","scene.frame":"Frame","scene.points":"Loaded points","scene.frameId":"Frame","scene.mouse":"Drag to rotate · Scroll to zoom · Right-drag to pan",
    "data.title":"Dataset","data.load":"Load dataset","data.note":"For real data, run the ROS exporter into slam-viewer/data/session/ and redeploy the site.","data.algorithm":"Algorithm","data.frames":"Scan frames","data.duration":"Duration",
    "play.title":"Motion playback","play.speed":"Playback speed","pose.title":"Current pose","pose.attitude":"Attitude (ZYX Euler angles)",
    "layers.title":"Render layers","layers.map":"Accumulated point-cloud map","layers.scan":"Current scan","layers.path":"Full trajectory","layers.device":"Sensor frame & heading",
    "footer.disclaimer":"The bundled dataset is synthetic. Import converted FAST-LIO2 ROS Bag data for real replay.","status.loading":"Loading dataset…","status.ready":"Dataset ready","status.error":"Dataset load failed","status.playing":"PLAYING","status.paused":"PAUSED","status.end":"END","toast.loaded":"Dataset loaded","toast.demo":"Showing synthetic sample data, not a real measurement.","toast.fetchError":"Could not load dataset. Check paths and deployment.","toast.frameError":"Could not load point-cloud frame."
  }
};
let language = localStorage.getItem("researcher-site-lang") || "zh";
function t(key){ return translations[language]?.[key] || key; }
function setLanguage(){
  document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach(el => el.textContent = t(el.dataset.i18n));
  document.querySelectorAll("[data-i18n-title]").forEach(el => el.title = t(el.dataset.i18nTitle));
  $("languageButton").textContent = language === "zh" ? "EN" : "中文";
}
$("languageButton").addEventListener("click", () => {
  language = language === "zh" ? "en" : "zh";
  localStorage.setItem("researcher-site-lang", language);
  setLanguage();
});
setLanguage();

let toastTimer;
function toast(message){
  const el = $("toast"); el.textContent = message; el.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

const canvas = $("slamCanvas");
const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x071522, 1);
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x071522, 0.0022);
const camera = new THREE.PerspectiveCamera(55, 1, 0.05, 20000);
camera.up.set(0,0,1);
camera.position.set(18,-24,18);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0,0,0);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.screenSpacePanning = true;
const ambient = new THREE.HemisphereLight(0xb9e8ff,0x17263a,2.0); scene.add(ambient);
const keyLight = new THREE.DirectionalLight(0xffffff,1.2); keyLight.position.set(10,-15,25); scene.add(keyLight);
const grid = new THREE.GridHelper(200,40,0x31536b,0x183248);
grid.rotation.x = Math.PI/2; grid.position.z = -0.03; scene.add(grid);
const axes = new THREE.AxesHelper(2.2); scene.add(axes);

const mapGeometry = new THREE.BufferGeometry();
const MAX_MAP_POINTS = 550000;
const mapPositions = new Float32Array(MAX_MAP_POINTS * 3);
const mapColors = new Float32Array(MAX_MAP_POINTS * 3);
mapGeometry.setAttribute("position", new THREE.BufferAttribute(mapPositions,3).setUsage(THREE.DynamicDrawUsage));
mapGeometry.setAttribute("color", new THREE.BufferAttribute(mapColors,3).setUsage(THREE.DynamicDrawUsage));
mapGeometry.setDrawRange(0,0);
const mapMaterial = new THREE.PointsMaterial({size:0.055, vertexColors:true, sizeAttenuation:true, transparent:true, opacity:0.78});
const mapObject = new THREE.Points(mapGeometry,mapMaterial); scene.add(mapObject);

const scanGeometry = new THREE.BufferGeometry();
const scanMaterial = new THREE.PointsMaterial({color:0x68f1d5,size:0.085,sizeAttenuation:true});
const scanObject = new THREE.Points(scanGeometry,scanMaterial); scene.add(scanObject);

const pathMaterial = new THREE.LineBasicMaterial({color:0xffd16d,transparent:true,opacity:0.9});
let pathObject = new THREE.Line(new THREE.BufferGeometry(),pathMaterial); scene.add(pathObject);

const sensor = new THREE.Group();
const bodyMesh = new THREE.Mesh(new THREE.BoxGeometry(0.72,0.46,0.24),new THREE.MeshStandardMaterial({color:0x43c9d5,metalness:0.45,roughness:0.35}));
sensor.add(bodyMesh);
const nose = new THREE.Mesh(new THREE.ConeGeometry(0.16,0.45,16),new THREE.MeshStandardMaterial({color:0xffc76c,metalness:0.2,roughness:0.4}));
nose.rotation.x = Math.PI/2; nose.position.set(0.42,0,0.02); sensor.add(nose);
const sensorAxes = new THREE.AxesHelper(1.7); sensor.add(sensorAxes); scene.add(sensor);

let manifest=null, frames=[], trajectory=[], dataBase="", currentIndex=-1, isPlaying=false, isLoading=false, queuedIndex=null, accumulatedCount=0;
let center = new THREE.Vector3(0,0,0), lastPosePosition = null, cachedFrames = new Map(), cacheLimit=24;
let playStartWall=0, playStartTime=0, speed=1, follow=false;
let mapVisible=true, scanVisible=true, pathVisible=true, deviceVisible=true;

function resize(){
  const rect=$("canvasWrap").getBoundingClientRect();
  const w=Math.max(1,rect.width),h=Math.max(1,rect.height);
  renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe($("canvasWrap")); resize();

function clearMap(){
  accumulatedCount=0; mapGeometry.setDrawRange(0,0);
  mapGeometry.attributes.position.needsUpdate=true;mapGeometry.attributes.color.needsUpdate=true;
  $("pointCounter").textContent="0";
}
function rgbForHeight(z,minZ,maxZ){
  const f=Math.max(0,Math.min(1,(z-minZ)/(Math.max(0.01,maxZ-minZ))));
  const c=new THREE.Color(); c.setHSL(0.56-f*0.34,0.78,0.48+f*0.12); return c;
}
function appendToMap(floatData){
  const count=Math.floor(floatData.length/4);
  const zVals=[];
  for(let i=0;i<count;i++) zVals.push(floatData[i*4+2]);
  let minZ=Infinity,maxZ=-Infinity;
  for(const z of zVals){if(z<minZ)minZ=z;if(z>maxZ)maxZ=z;}
  const stride=Math.max(1,Math.ceil(count/18000));
  for(let i=0;i<count && accumulatedCount<MAX_MAP_POINTS;i+=stride){
    const x=floatData[i*4]-center.x, y=floatData[i*4+1]-center.y, z=floatData[i*4+2]-center.z;
    const k=accumulatedCount*3, c=rgbForHeight(floatData[i*4+2],minZ,maxZ);
    mapPositions[k]=x;mapPositions[k+1]=y;mapPositions[k+2]=z;
    mapColors[k]=c.r;mapColors[k+1]=c.g;mapColors[k+2]=c.b;accumulatedCount++;
  }
  mapGeometry.setDrawRange(0,accumulatedCount);
  mapGeometry.attributes.position.needsUpdate=true;mapGeometry.attributes.color.needsUpdate=true;
  $("pointCounter").textContent=accumulatedCount.toLocaleString();
}
function setCurrentScan(floatData){
  const n=Math.floor(floatData.length/4), pos=new Float32Array(n*3);
  for(let i=0;i<n;i++){pos[i*3]=floatData[i*4]-center.x;pos[i*3+1]=floatData[i*4+1]-center.y;pos[i*3+2]=floatData[i*4+2]-center.z;}
  scanGeometry.setAttribute("position",new THREE.BufferAttribute(pos,3));
  scanGeometry.computeBoundingSphere();
}
function parseCSV(text){
  const lines=text.trim().split(/\r?\n/);if(lines.length<2)return [];
  const keys=lines[0].split(",");
  return lines.slice(1).filter(Boolean).map(line=>{
    const v=line.split(","),o={};keys.forEach((k,i)=>o[k]=Number(v[i]));
    return o;
  }).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)&&Number.isFinite(p.z));
}
function poseOf(f){return f.pose || {x:0,y:0,z:0,qx:0,qy:0,qz:0,qw:1};}
function quatFromPose(p){return new THREE.Quaternion(p.qx||0,p.qy||0,p.qz||0,(p.qw===undefined)?1:p.qw).normalize();}
function updatePath(){
  if(pathObject)scene.remove(pathObject);
  const points=trajectory.map(p=>new THREE.Vector3(p.x-center.x,p.y-center.y,p.z-center.z));
  const geometry=new THREE.BufferGeometry().setFromPoints(points);
  pathObject=new THREE.Line(geometry,pathMaterial);pathObject.visible=pathVisible;scene.add(pathObject);
}
function computeCenter(){
  const src=trajectory.length?trajectory:frames.map(f=>poseOf(f));
  if(!src.length){center.set(0,0,0);return;}
  let min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  for(const p of src){const v=[p.x,p.y,p.z];for(let a=0;a<3;a++){min[a]=Math.min(min[a],v[a]);max[a]=Math.max(max[a],v[a]);}}
  center.set((min[0]+max[0])/2,(min[1]+max[1])/2,(min[2]+max[2])/2);
}
function resetCamera(){
  controls.target.set(0,0,0);camera.position.set(18,-24,18);camera.up.set(0,0,1);controls.update();
}
async function fetchFrame(index){
  if(cachedFrames.has(index)){const v=cachedFrames.get(index);cachedFrames.delete(index);cachedFrames.set(index,v);return v;}
  const item=frames[index];const response=await fetch(new URL(item.file,dataBase));
  if(!response.ok)throw new Error(`Frame ${index}: HTTP ${response.status}`);
  const buffer=await response.arrayBuffer();
  if(buffer.byteLength%16!==0)throw new Error(`Invalid binary frame: ${item.file}`);
  const values=new Float32Array(buffer);
  cachedFrames.set(index,values);
  while(cachedFrames.size>cacheLimit)cachedFrames.delete(cachedFrames.keys().next().value);
  return values;
}
function setTelemetry(frame){
  const p=poseOf(frame),q=quatFromPose(p);
  const roll=Math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x*q.x+q.y*q.y));
  const sinp=2*(q.w*q.y-q.z*q.x);
  const pitch=Math.asin(Math.max(-1,Math.min(1,sinp)));
  const yaw=Math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z));
  const deg=x=>(x*180/Math.PI).toFixed(1)+"°";
  $("posX").textContent=Number(p.x).toFixed(3);$("posY").textContent=Number(p.y).toFixed(3);$("posZ").textContent=Number(p.z).toFixed(3);
  $("rollValue").textContent=deg(roll);$("pitchValue").textContent=deg(pitch);$("yawValue").textContent=deg(yaw);
  $("quaternionValue").textContent=`[${(p.qx||0).toFixed(3)}, ${(p.qy||0).toFixed(3)}, ${(p.qz||0).toFixed(3)}, ${(p.qw??1).toFixed(3)}]`;
  sensor.position.set(p.x-center.x,p.y-center.y,p.z-center.z);sensor.quaternion.copy(q);
  if(follow){
    if(lastPosePosition){const d=sensor.position.clone().sub(lastPosePosition);camera.position.add(d);controls.target.add(d);}
    else controls.target.copy(sensor.position);
  }
  lastPosePosition=sensor.position.clone();
}
function formatTime(sec){
  sec=Math.max(0,sec||0);const m=Math.floor(sec/60),s=sec-m*60;
  return `${String(m).padStart(2,"0")}:${s.toFixed(2).padStart(5,"0")}`;
}
function frameTime(i){return Number(frames[i]?.time ?? frames[i]?.relative_time ?? i*0.1);}
function updateTimeUI(i){
  const time=frameTime(i),duration=frameTime(Math.max(0,frames.length-1));
  $("currentTime").textContent=formatTime(time);$("totalTime").textContent=formatTime(duration);
  $("timeline").value=String(i);$("frameCounter").textContent=`${i+1} / ${frames.length}`;
}
async function goToFrame(target){
  if(!frames.length)return;
  target=Math.max(0,Math.min(frames.length-1,Math.floor(target)));
  if(isLoading){queuedIndex=target;return;}
  isLoading=true;
  try{
    if(target<currentIndex){clearMap();currentIndex=-1;lastPosePosition=null;}
    for(let i=currentIndex+1;i<=target;i++){
      const values=await fetchFrame(i);
      appendToMap(values);
      currentIndex=i;
      if(i===target){
        setCurrentScan(values);
        setTelemetry(frames[i]);
        updateTimeUI(i);
      }
    }
    if(target===currentIndex && currentIndex>=0){
      setCurrentScan(await fetchFrame(target));setTelemetry(frames[target]);updateTimeUI(target);
    }
  }catch(err){console.error(err);toast(t("toast.frameError"));pause();}
  finally{
    isLoading=false;
    if(queuedIndex!==null){const next=queuedIndex;queuedIndex=null;if(next!==currentIndex)goToFrame(next);}
  }
}
function pause(){
  isPlaying=false;$("playButton").textContent="▶";$("playState").textContent=t("status.paused");
}
function play(){
  if(!frames.length)return;
  if(currentIndex>=frames.length-1)goToFrame(0);
  isPlaying=true;playStartWall=performance.now();playStartTime=frameTime(Math.max(0,currentIndex));
  $("playButton").textContent="Ⅱ";$("playState").textContent=t("status.playing");
}
function tickPlayback(now){
  if(!isPlaying||!frames.length||currentIndex<0)return;
  const targetTime=playStartTime+(now-playStartWall)/1000*speed;
  if(targetTime>=frameTime(frames.length-1)){
    if(!isLoading && currentIndex<frames.length-1)goToFrame(frames.length-1);
    if(currentIndex>=frames.length-1)pause();
    return;
  }
  let lo=0,hi=frames.length-1;
  while(lo<hi){const mid=(lo+hi+1)>>1;if(frameTime(mid)<=targetTime)lo=mid;else hi=mid-1;}
  if(lo>currentIndex && !isLoading)goToFrame(lo);
}
function updateLayerVisibility(){
  mapObject.visible=mapVisible;scanObject.visible=scanVisible;pathObject.visible=pathVisible;sensor.visible=deviceVisible;
}
function animate(now){
  requestAnimationFrame(animate);tickPlayback(now);controls.update();renderer.render(scene,camera);
}
requestAnimationFrame(animate);

async function loadDataset(url){
  pause();$("sceneStatus").textContent=t("status.loading");
  try{
    const response=await fetch(url);if(!response.ok)throw new Error(`Manifest HTTP ${response.status}`);
    const nextManifest=await response.json();
    if(!Array.isArray(nextManifest.frames)||!nextManifest.frames.length)throw new Error("manifest.frames is empty");
    const baseUrl=new URL(".",new URL(url,window.location.href));
    const trajectoryResponse=await fetch(new URL(nextManifest.trajectory||"trajectory.csv",baseUrl));
    if(!trajectoryResponse.ok)throw new Error("trajectory file not found");
    const nextTrajectory=parseCSV(await trajectoryResponse.text());
    manifest=nextManifest;frames=nextManifest.frames;trajectory=nextTrajectory;
    dataBase=baseUrl;
    currentIndex=-1;cachedFrames.clear();lastPosePosition=null;clearMap();
    computeCenter();updatePath();resetCamera();
    $("algorithmValue").textContent=nextManifest.algorithm||"FAST-LIO2";
    $("datasetFrames").textContent=frames.length.toLocaleString();
    const duration=frameTime(frames.length-1);$("datasetDuration").textContent=formatTime(duration);
    $("timeline").max=String(frames.length-1);$("timeline").value="0";
    $("datasetStatus").textContent=nextManifest.synthetic?"DEMO":"LOADED";
    $("frameId").textContent=nextManifest.coordinate_frame||"odom / map";
    $("sceneStatus").textContent=t("status.ready");
    await goToFrame(0);
    toast(t("toast.loaded"));
    if(nextManifest.synthetic)toast(t("toast.demo"));
  }catch(err){
    console.error(err);$("sceneStatus").textContent=t("status.error");toast(t("toast.fetchError"));
  }
}
$("loadDataset").addEventListener("click",()=>loadDataset($("datasetSelect").value));
$("playButton").addEventListener("click",()=>isPlaying?pause():play());
$("restartButton").addEventListener("click",()=>{pause();goToFrame(0);});
$("previousButton").addEventListener("click",()=>{pause();goToFrame(Math.max(0,currentIndex-1));});
$("nextButton").addEventListener("click",()=>{pause();goToFrame(Math.min(frames.length-1,currentIndex+1));});
$("stopButton").addEventListener("click",()=>{pause();goToFrame(0);});
$("timeline").addEventListener("input",e=>{pause();goToFrame(Number(e.target.value));});
$("speedSelect").addEventListener("change",e=>{
  const now=performance.now();if(isPlaying){playStartTime=frameTime(Math.max(0,currentIndex));playStartWall=now;}
  speed=Number(e.target.value)||1;
});
$("resetCamera").addEventListener("click",resetCamera);
$("followToggle").addEventListener("change",e=>{follow=e.target.checked;lastPosePosition=null;if(follow&&currentIndex>=0)setTelemetry(frames[currentIndex]);});
$("mapToggle").addEventListener("change",e=>{mapVisible=e.target.checked;updateLayerVisibility();});
$("scanToggle").addEventListener("change",e=>{scanVisible=e.target.checked;updateLayerVisibility();});
$("pathToggle").addEventListener("change",e=>{pathVisible=e.target.checked;updateLayerVisibility();});
$("deviceToggle").addEventListener("change",e=>{deviceVisible=e.target.checked;updateLayerVisibility();});
updateLayerVisibility();
loadDataset("data/demo/manifest.json");
