"use strict";
const chief="Jefe de microrred", pilot="Operador", $=id=>document.getElementById(id);
const main=$("main"), area=[-78.03,-77.11,-10.26,-8.41];
const places={Huaraz:[-9.534568,-77.529311],Marcac:[-9.483906,-77.539745],Paria:[-9.489942,-77.517120],Marian:[-9.513511,-77.503576]};
let state={},role="",screen="",id="",timer,clockOffset=0,seq=0;
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const paths={cross:"M9 3h6v6h6v6h-6v6H9v-6H3V9h6z",route:"M3 17l5-9 6 8 7-12 M16 4h5v5",box:"M3 7l9-4 9 4v11l-9 4-9-4z M3 7l9 5 9-5 M12 12v10",eye:"M2 12Q12-2 22 12Q12 26 2 12z M15 12a3 3 0 1 1-6 0a3 3 0 1 1 6 0",radio:"M8 20l4-12 4 12 M6 5q-5 6 0 11 M18 5q5 6 0 11",clock:"M12 3a9 9 0 1 1-.1 0 M12 6v6l4 3"};
const icon=k=>`<span class="icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[k]}"/></svg></span>`;
const roles=[["jefe",chief,"cross","Transforma una alerta en una solicitud de ayuda, confirma la propuesta y sigue la entrega."],["operador","Operador de drones","radio","Evalúa la ruta y el equipo, revisa los permisos y supervisa el vuelo simulado."]];
const href=(tab,key="")=>`#${role===chief?"jefe":"operador"}/${tab}${key?"/"+key:""}`;
const link=(url,title,cls="secondary")=>`<a class="btn ${cls}" href="${url}">${title}</a>`;
const title=(h,p,btn="")=>`<div class="title"><h1>${h}</h1>${btn}</div><p class="sub">${p}</p>`;
const field=(key,title,type,value,extra="")=>`<label>${title}<input id="${key}" type="${type}" value="${esc(value)}" ${extra}></label>`;
const metrics=items=>`<div class="metrics">${items.map(([t,v])=>`<div><small>${esc(t)}</small><b>${esc(v)}</b></div>`).join("")}</div>`;
const opts=(collection,picked)=>Object.entries(collection).map(([k,v])=>`<option value="${esc(k)}" ${v.disponible===false?"disabled":""} ${k===picked?"selected":""}>${esc(v.nombre)}</option>`).join("");
const action=(key,title,cls="")=>`<button type="button" id="${key}" class="${cls}">${title}</button>`;
const notify=msg=>{$("notice").textContent=msg;setTimeout(()=>{if($("notice").textContent===msg)$("notice").textContent=""},5000)};
async function fetchJSON(url,init){const res=await fetch(url,init);let data;try{data=await res.json()}catch{throw Error("No se pudo leer la respuesta del servidor")}if(!res.ok)throw Error(data.error||"No se pudo guardar");return data}
async function refresh(){state=await fetchJSON("/api/estado");clockOffset=state.ahora*1000-Date.now()}
function button(key,fn){if(!$(key))return;$(key).onclick=async e=>{const b=e.currentTarget;clearFieldError(b);if($("err"))$("err").textContent="";b.disabled=true;try{await fn()}catch(err){if(!err.field)fieldError(key,err.message);if($("err"))$("err").textContent=err.message}finally{b.disabled=false}}}
async function post(op,input){return fetchJSON("/api/"+op,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...input,rol:role})})}
async function fileData(input){const f=$(input)?.files[0];if(!f)return null;if(f.size>1500000)rejectField(input,"El máximo por archivo es 1,5 MB.");if(!["application/pdf","image/jpeg","image/png"].includes(f.type))rejectField(input,"Selecciona un PDF, JPEG o PNG.");const url=await new Promise((ok,no)=>{const reader=new FileReader();reader.onload=()=>ok(reader.result);reader.onerror=no;reader.readAsDataURL(f)});return {nombre:f.name,base64:url.split(",")[1]}}
function map(a,b,{coverage=area,line=[],drone=null,edit=false,delivery=null,radius=300,caption="Huaraz · Áncash"}={}){
const config=esc(JSON.stringify({a,b,coverage,line,drone,caption,delivery,radius}));
return `<mapa-ayrni class="map ${edit?"edit":""}" id="terrain" data-config="${config}"></mapa-ayrni>`}
function home(){main.innerHTML=`<section class="hero"><div class="intro"><span class="tag">Simulación humanitaria · Áncash</span><h1>Conectando vidas desde el aire.</h1><p>En las comunidades altoandinas, el relieve dificulta el traslado de insumos médicos. AYRNI ayuda a la microrred de Huaraz a planificar y seguir entregas con drones.</p>${link("#roles","Usar AYRNI &nbsp; →","")}</div>${map(places.Huaraz,places.Marcac,{caption:"Corredor de ejemplo · Huaraz → Marcac"})}</section><section class="section"><h2>De la alerta a la entrega</h2><div class="cards">${[["cross","Solicitar ayuda","El jefe ubica la necesidad en el mapa y define qué se transporta."],["route","Evaluar el vuelo","El operador compara rutas según relieve, clima, carga y batería."],["eye","Seguir la misión","El jefe aprueba la propuesta y ambos siguen el recorrido simulado."]].map(([i,h,p])=>`<article class="card">${icon(i)}<h3>${h}</h3><p>${p}</p></article>`).join("")}</div></section>`}
function choose(){main.innerHTML=title("Elige tu rol","La microrred y el operador comparten las mismas solicitudes. Puedes cambiar de rol durante la demostración.")+`<div class="cards">${roles.map(([k,h,i,p])=>`<a class="role card" href="#${k}/solicitudes">${icon(i)}<h2>${h}</h2><p>${p}</p><strong>Entrar como ${k} →</strong></a>`).join("")}</div>`}
function nav(){return `<div class="eyebrow">Microrred Huaraz · ${esc(role)}</div><nav aria-label="Menú de ${esc(role)}">${[["solicitudes","Solicitudes"],...(role===pilot?[["drones","Drones"]]:[]),["modelos","Modelos"],["seguimiento","Seguimiento"],["historial","Historial"]].map(([k,v])=>`<a class="${screen===k||k==="solicitudes"&&["nueva","detalle","editar"].includes(screen)?"active":""}" href="${href(k)}">${v}</a>`).join("")}</nav>`}
function list(tracking=false){const rows=Object.entries(state.request).filter(([,v])=>!tracking||["En vuelo","Finalizada","Sincronizada","Aprobada"].includes(v.estado));return title(tracking?"Seguimiento":"Solicitudes",tracking?"Operaciones aprobadas y vuelos de la microrred.":"Consulta el estado de cada misión y abre su detalle.",role===chief&&!tracking?link(href("nueva"),"+ Nueva solicitud",""):"")+`<section class="card">${rows.length?rows.map(([k,v])=>`<div class="listrow"><div><span class="status">${esc(v.estado)}</span><h3>${esc(v.contenido)}</h3><p>${esc(v.tipo)} · ${esc(v.fecha||"18/02/2024")} · ${esc(v.hora)} h · ${esc(v.peso)} kg</p></div>${link(href("detalle",k),"Abrir misión →")}</div>`).join(""):`${icon(tracking?"radio":"box")}<h3>${tracking?"Aún no hay vuelos aprobados":"La bandeja está vacía"}</h3><p>${tracking?"Las misiones aparecerán aquí al recibir la aprobación final.":role===chief?"Crea una solicitud para que el operador evalúe la ruta.":"Las solicitudes enviadas por el jefe aparecerán aquí."}</p>`}</section>`}
const num=(k,t,v,min,max,step="any")=>field(k,t,"number",v,`required min="${min}" max="${max}" step="${step}"`);
const val=k=>$(k).value;
const coordText=p=>p?p.map(x=>Number(x).toFixed(5)).join(", "):"Sin ubicar";
function editor(a,b,modelKey,onchange=()=>{},limit=null){
let side=limit?"a":"b";
const points={a,b};
function draw(line=[],routeState){const coverage=state.model[modelKey()].area;
const config={coverage,line,routeState,edit:true,delivery:limit?.b||points.b,radius:limit?.radio||Number($("radius")?.value)||300,caption:"Zona de entrega · Huaraz y Cordillera Blanca"};
if($("terrain"))$("terrain").paint({...points,...config});
else $("mapArea").innerHTML=map(points.a,points.b,config);
$("terrain").onPoint=set;$("terrain").caption.textContent=config.caption;
$("endpoints").innerHTML=`<div><b>A · Partida</b><span>${points.a?coordText(points.a):"Por confirmar en campo"}</span></div><div><b>B · Entrega</b><span>${points.b?coordText(points.b):"Marca el punto solicitado"}</span></div>`;
for(const k of ["a","b"]){$("set"+k).setAttribute("aria-pressed",k===side);$("val"+k).value=points[k]?coordText(points[k]):""}
}
function set(p){const [w,e,s,n]=state.model[modelKey()].area;if(p.length!==2||!p.every(Number.isFinite)||p[0]<s||p[0]>n||p[1]<w||p[1]>e){draw();fieldError("set"+side,"El punto debe estar dentro del marco de cobertura.");return}if(side==="b" && limit && distanceKm(p,limit.b)*1000>limit.radio){draw();fieldError("setb",`El destino está a ${Math.round(distanceKm(p,limit.b)*1000)} m del centro. Selecciona un punto dentro de ${limit.radio} m.`);return}
clearFieldError($("set"+side));points[side]=p.map(x=>+x.toFixed(6));if(side==="a")side="b";onchange(points);draw();if(!$("terrain").viewer.getBounds().contains(p))$("terrain").viewer.panTo(p)}
for(const k of ["a","b"]){$("set"+k).onclick=()=>{side=k;draw()};$("val"+k).onchange=()=>{side=k;set(val("val"+k).split(",").map(Number))}}
button("extent",()=>{$("terrain").viewer.fitBounds($("terrain").bounds(state.model[modelKey()].area))});
for(const [name,p] of Object.entries(places))$("place"+name).onclick=()=>set(p);
if($("clearA"))$("clearA").onclick=()=>{points.a=null;side="b";onchange(points);draw()};
draw();return {points,draw}}
function mapControls(){return `<div class="actions">${action("seta","A · Partida sugerida","choice")}${action("setb","B · Punto de entrega","choice")} ${action("extent","Ver cobertura","secondary")}</div><div id="mapArea"></div><div id="endpoints" class="endpoints" aria-live="polite"></div><details><summary>Ubicar por localidad o coordenadas</summary><p>Selecciona origen o destino arriba y elige una localidad.</p><div class="actions">${Object.keys(places).map(n=>action("place"+n,n,"secondary")).join("")}</div><div class="grid">${field("vala","A · Latitud, longitud","text","")}${field("valb","B · Latitud, longitud","text","")}</div></details>`}
const types=[["Traslado médico","box","Kit de medicamentos",.5],["Emergencia","cross","Suministros de atención urgente",.4],["Búsqueda","eye","Observación visual simulada",0]];
function requestForm(req){const stamp=limaStamp(30);const d=req||{tipo:"Traslado médico",modelo:state.modelo_preferido,fecha:stamp.slice(0,10),hora:stamp.slice(11),radio:300,contenido:types[0][2],peso:.5};
main.innerHTML=nav()+title(req?"Corregir solicitud":"Nueva solicitud","Ubica la ruta, describe la ayuda y envíala al operador.")+`<form id="requestForm"><div class="cols"><section class="card"><div class="mission-band"><span>Microrred de Huaraz</span><h2>Área de entrega</h2><p>Marca B donde se necesita la ayuda. El radio indica cuánto puede ajustar el operador el punto de llegada.</p></div>${num("radius","Radio permitido alrededor de B (m)",d.radio||300,25,5000)}${mapControls()}${action("clearA","Dejar la partida al operador","secondary")}<p>La partida A es opcional. El operador confirma la base en campo.</p><label>Modelo de cobertura<select id="model">${opts(state.model,d.modelo)}</select></label><small>La línea punteada delimita la cobertura del modelo.</small></section><section class="card"><h2>Datos de la misión</h2><div class="actions">${types.map(([k])=>action(k,k,"choice")).join("")}</div><label>Insumo u objetivo<textarea required maxlength="500" id="cargo">${esc(d.contenido)}</textarea></label><div class="grid">${num("kg","Carga útil (kg)",d.peso,0,100)}${departureFields(d)}</div><div id="estimatedDrone" aria-live="polite"></div><small>Estimación inicial en línea recta, sin viento, con 20 % de reserva. El operador verifica clima y relieve.</small><p>${d.fecha?"Salida programada en hora de Perú.":"Reproducción histórica · 18 de febrero de 2024."}</p><label>Documento o foto opcional<input type="file" id="proof" accept="image/jpeg,image/png,application/pdf"></label>${action("ocr","Leer texto de la foto","secondary")}<p id="ocrout" aria-live="polite"></p><button>Enviar al operador →</button><p id="err" class="error" role="alert"></p></section></div></form>`;
refreshTimeLimit();if($("fecha"))$("fecha").addEventListener("input",refreshTimeLimit);
let type=d.tipo;const setType=k=>{type=k;for(const [n] of types)$(n).setAttribute("aria-pressed",n===k)};setType(type);
for(const [k,,cargo,kg] of types)$(k).onclick=()=>{setType(k);$("cargo").value=cargo;$("kg").value=kg;showEstimate(ed.points)};
const ed=editor(d.a,d.b,()=>val("model"),showEstimate);$("kg").oninput=()=>showEstimate(ed.points);showEstimate(ed.points);$("radius").oninput=()=>ed.draw();$("model").onchange=()=>ed.draw();
button("ocr",async()=>{const file=$("proof").files[0];if(!file||!file.type.startsWith("image/"))rejectField("proof","Selecciona primero una foto JPEG o PNG.");const r=await fetchJSON("/ocr",{method:"POST",body:file});$("ocrout").textContent=r.texto?"Texto reconocido. Revísalo en el campo de insumo.":"Sin texto legible";if(r.texto)$("cargo").value=r.texto.slice(0,500)});
$("requestForm").onsubmit=async e=>{e.preventDefault();const b=e.submitter;b.disabled=true;try{checkDeparture();checkRoute(ed.points,state.model[val("model")].area,true);if($("proof").files[0] && !["image/jpeg","image/png","application/pdf"].includes($("proof").files[0].type))rejectField("proof","Adjunta una imagen JPEG, PNG o PDF.");if(!val("cargo").trim())rejectField("cargo","Describe el insumo u objetivo de la misión.");const r=await post(req?"reenviar":"crear",{id,revision:d.revision,...ed.points,fecha:$("fecha")?val("fecha"):null,radio:+val("radius"),tipo:type,modelo:val("model"),hora:val("hora"),contenido:val("cargo"),peso:+val("kg"),adjunto:await fileData("proof")});location.hash=href("detalle",r.id);notify("Solicitud enviada al operador")}catch(ex){$("err").textContent=ex.message}finally{b.disabled=false}}}
const specLabels={velocidad:"Velocidad de crucero (m/s)",viento:"Límite de viento (m/s)",techo:"Techo (m s. n. m.)",energia:"Energía disponible (Wh)",vacio:"Masa en vacío (kg)",maximo:"Masa máxima de operación (kg)",embalaje:"Embalaje (kg)",autonomia:"Autonomía de referencia (min)",salud:"Salud de batería (%)"};
function catalog(isModel){const group=isModel?state.model:state.drone;
main.innerHTML=nav()+title(isModel?"Modelos de simulación":"Flota de drones",isModel?"Ambos roles pueden registrar versiones de configuración dentro del área cubierta por los datos.":"Consulta las fichas técnicas o registra un equipo para evaluar solicitudes.")+`<div class="cards">${Object.values(group).map(d=>`<section class="card">${icon(isModel?"route":"radio")}<h3>${esc(d.nombre)}</h3><p>${esc(isModel?(d.motor==="cumira"?(d.disponible?"Ensamble oficial disponible":"Pendiente del paquete de pesos verificado"):d.motor==="mock"?"Mock meteorológico con relieve":"Referencia GFS histórica"):d.tipo)}</p>${isModel?`<small>O/E ${d.area.slice(0,2).join(" / ")} · S/N ${d.area.slice(2).join(" / ")}</small>`:metrics([["Batería",d.energia+" Wh"],["Carga con embalaje",+(d.maximo-d.vacio).toFixed(2)+" kg"]])+`<details><summary>Ver especificaciones</summary>${Object.entries(specLabels).map(([k,v])=>`<p>${v} · ${d[k]}</p>`).join("")}</details>`}</section>`).join("")}</div><details class="card"><summary>${isModel?"Registrar versión del modelo":"Agregar o importar dron"}</summary><form id="catalogForm"><p>${isModel?"El motor y la cobertura definen esta versión. También puedes importar su ficha JSON.":"Completa o importa una ficha JSON y verifica sus datos antes de guardar."}</p><label>Importar ficha JSON<input id="jsonFile" type="file" accept=".json,application/json"></label>${field("name","Nombre de la versión o equipo","text","","required maxlength=100")}<div class="grid">${isModel?`<label>Motor<select id="motor"><option value="mock">Mock GFS + relieve</option><option value="gfs">GFS histórico</option><option value="cumira">Cumira final · CNN + GRU</option></select></label>${["Oeste","Este","Sur","Norte"].map((t,i)=>num("lim"+i,t,area[i],area[i-i%2],area[i-i%2+1])).join("")}`:`<label>Tipo de equipo<select id="dtype"><option>Comercial</option><option>Modificado</option><option>Personalizado</option></select></label>${Object.entries(specLabels).map(([k,v])=>num(k,v,state.drone.m350[k],0,20000)).join("")}`}</div><button>Guardar ${isModel?"versión":"dron"}</button><p id="err" class="error" role="alert"></p></form></details>`;
$("jsonFile").onchange=async()=>{try{const d=JSON.parse(await $("jsonFile").files[0].text());$("name").value=d.nombre||"";if(isModel){$("motor").value=d.motor;d.area.forEach((n,i)=>$("lim"+i).value=n)}else{$("dtype").value=d.tipo;for(const k in specLabels)$(k).value=d[k]??""}notify("Ficha importada para revisión")}catch{fieldError("jsonFile","La ficha JSON no tiene el formato esperado.")}};
$("catalogForm").onsubmit=async e=>{e.preventDefault();e.submitter.disabled=true;try{if(!val("name").trim())rejectField("name","Escribe un nombre para esta ficha.");
if(isModel){for(const i of [0,2])if(+val("lim"+(i+1)) - +val("lim"+i)<.005)rejectField("lim"+(i+1),"El extremo superior debe superar al inferior por al menos 0,005 grados.")}
else {
 const limits={velocidad:[1,50],viento:[.1,40],techo:[100,12000],energia:[1,20000],vacio:[.1,200],maximo:[.2,250],embalaje:[0,20],autonomia:[1,300],salud:[1,100]};
 for(const [k,[lo,hi]] of Object.entries(limits))if(+val(k)<lo||+val(k)>hi)rejectField(k,`Introduce un valor entre ${lo} y ${hi}.`);
 if(+val("maximo")<=+val("vacio")+ +val("embalaje"))rejectField("maximo","La masa máxima debe superar la masa en vacío más el embalaje.");
}
const d=isModel?{motor:val("motor"),area:area.map((_,i)=>+val("lim"+i))}:{tipo:val("dtype"),...Object.fromEntries(Object.keys(specLabels).map(k=>[k,+val(k)]))};await post(isModel?"model":"drone",{...d,nombre:val("name")});await render();notify("Ficha registrada")}catch(ex){$("err").textContent=ex.message;e.submitter.disabled=false}}}
function fileLink(key,d,label){return d[key]?`<p>${esc(label)} · <a download="${esc(d[key].nombre)}" href="/api/adjunto?id=${encodeURIComponent(id)}&campo=${key}">${esc(d[key].nombre)}</a></p>`:""}
function summaryPlan(p,interactive=false){
const rows=p.alternativas||[];
return `<div class="decision ${p.viable?"good":"warn"}"><h3>${p.viable?"Ruta recomendada · "+esc(p.ruta):"Ninguna ruta viable para esta salida"}</h3><p>${p.viable?"Se priorizan las rutas favorables y luego el menor consumo de energía. "+esc(p.motivo):"Trazado "+esc(p.ruta)+" · "+esc(p.motivo)}</p></div>
<p>Predicción · ${esc(p.fuente_meteo||"Archivo histórico")}</p>
${p.viable?metrics([["Distancia de ida",p.km+" km"],["Misión completa",p.total_min+" min"],["Batería al regreso",p.reserva_pct+" %"]]):""}
<div class="route-weather">${forecastPanel(p.meteorologia,p.ruta)}</div><h3>Rutas calculadas</h3><div class="route-list">${rows.map((c,i)=>`<article><b>${esc(c.ruta)}</b> · ${esc(c.estado)}${c.km!=null?" · "+c.km+" km de ida":""}<p>${esc(c.motivo||"Sin detalle en este registro anterior.")} ${esc(c.comparacion||"")}</p>${c.coords?.length?`<details><summary>Coordenadas del trazado</summary><ol class="route-coords">${c.coords.map(pt=>`<li>${coordText(pt)}</li>`).join("")}</ol></details>`:""}${c.energia_Wh!=null?`<small>Consumo estimado: ${c.energia_Wh} Wh</small> `:""}${interactive&&c.coords?.length?`<button class="secondary" type="button" data-route="${i}">Ver ${esc(c.ruta)} en el mapa</button>`:""}</article>`).join("")}</div>
<p>Distancia del trazado ${esc(p.ruta)} a la referencia de Anta · ${p.aerodromo_km} km.</p>`;}
function review(d){
const estimate=fleetEstimate(d.peso,d.a||places.Huaraz,d.b),pick=estimate.choice;
return `<section class="card"><h2>Evaluación del operador</h2><p>${pick?`Sugerido por carga y alcance preliminar · <b>${esc(pick.d.nombre)}</b>`:"Revisa la carga y distancia: la estimación inicial no identifica un equipo adecuado. Puedes devolver la solicitud."}</p><div class="grid"><label>Dron para la misión<select id="drone">${opts(state.drone,pick?.id||"m350")}</select></label><label>Modelo<select id="model">${opts(state.model,d.modelo)}</select></label>${departureFields(d)}${num("reserve","Reserva mínima (%)",20,5,80)}</div><h3>Ruta propuesta</h3><p>Confirma la partida en campo. ${d.a?"La microrred sugirió el punto A.":"Se propone el hospital de Huaraz como base inicial."} Ajusta B dentro del círculo de ${d.radio||300} m.</p>${mapControls()}${action("evaluate","Calcular ruta y verificar capacidad")}<div id="result" aria-live="polite"></div><div id="preflight" hidden><label><input type="checkbox" id="checked"> Revisé carga, equipo y espacio aéreo del escenario.</label><label><input type="checkbox" id="requirePermit"> El escenario requiere coordinación adicional.</label>${field("ref","Referencia de coordinación (si aplica)","text","")}<label>Adjuntar permiso opcional (PDF o imagen)<input type="file" id="permit" accept="image/png,image/jpeg,application/pdf"></label>${action("sendProposal","Enviar propuesta al jefe")}</div><hr><label>Motivo para devolver o rechazar<textarea id="note" maxlength="500"></textarea></label>${action("return","Devolver para corrección","secondary")} ${action("decline","Rechazar solicitud","secondary")}</section>`}
function tracking(d,update=false){
const p=d.plan,plan=d.propuesta,elapsed=Math.min(p.total_min,Math.max(0,((Date.now()+clockOffset)/1000-d.inicio)*state.factor/60));
const end=elapsed>=p.total_min,delivery=elapsed>=p.ida_min&&elapsed<p.ida_min+3;
const leg=elapsed<p.ida_min?"ida":"regreso",points=p.perfil_tramo.filter(t=>t.tramo===leg);
const startAt=leg==="ida"?0:p.ida_min+3,endAt=leg==="ida"?p.ida_min:p.total_min;
const ends=leg==="ida"?[plan.a,plan.b]:[plan.b,plan.a];
const trace=[{lat:ends[0][0],lon:ends[0][1],minuto:startAt,elevacion_m:points[0].elevacion_m,consumo_Wh:leg==="ida"?0:p.perfil_tramo.filter(t=>t.tramo==="ida").at(-1).consumo_Wh},...points,{lat:ends[1][0],lon:ends[1][1],minuto:endAt,elevacion_m:points.at(-1).elevacion_m,consumo_Wh:leg==="ida"?points.at(-1).consumo_Wh:p.energia_Wh}];
const idx=trace.findIndex(t=>t.minuto>=elapsed);const v=trace[idx<0?trace.length-1:idx],u=trace[Math.max(0,(idx<0?trace.length-1:idx)-1)];
const ratio=Math.max(0,Math.min(1,(elapsed-u.minuto)/(v.minuto-u.minuto||1)));
const value=k=>u[k]+ratio*(v[k]-u[k]);const position=delivery?plan.b:[value("lat"),value("lon")];
const altitude=Math.round((delivery?points[0].elevacion_m:value("elevacion_m"))+(delivery||end?0:60));
const equip=state.drone[d.dron];const remaining=end?p.reserva_pct:Math.round(100*(1-value("consumo_Wh")/(equip.energia*equip.salud/100)));
const status=`${end?"Finalizada":delivery?"Entrega en destino":leg==="ida"?"Trayecto de ida":"Regreso al origen"} · Reproducción ×${state.factor} · telemetría simulada`;
const info=`<progress class="track" aria-label="Avance de la misión" max="${p.total_min}" value="${elapsed}"></progress>${metrics([["Altitud estimada",altitude+" m s. n. m."],["Batería",remaining+" %"],["Tiempo simulado",elapsed.toFixed(1)+" min"]])}${role===pilot?camera(position,Math.atan2((v.lon-u.lon)*.986,v.lat-u.lat),altitude):""}`;
if($("flightStatus") && update){
  $("terrain").aircraft.setLatLng(position);
  $("flightStatus").textContent=status;
  $("flightInfo").innerHTML=info;
  return;
}
return `<h2>Seguimiento del vuelo</h2><p id="flightStatus">${status}</p>${map(plan.a,plan.b,{line:p.coords,drone:position,caption:"Posición estimada del dron · simulación"})}<div id="flightInfo">${info}</div>`;
}

function detail(d){
const doReview=role===pilot&&d.estado==="Solicitada", flying=!!d.inicio,proposal=d.propuesta;
main.innerHTML=nav()+title(esc(d.contenido),`${esc(d.tipo)} · ${esc(d.estado)}`,link(href("solicitudes"),"← Bandeja"))+`<div class="cols"><div>${doReview?review(d):`<section class="card" id="flight">${flying?tracking(d):`<h2>${proposal?"Propuesta del operador":"Ruta solicitada"}</h2>${map((proposal||d).a,(proposal||d).b,{line:d.plan?.coords,coverage:state.model[(proposal||d).modelo].area,delivery:d.b,radius:d.radio||300})}${proposal?`<p><b>${esc(state.drone[d.dron].nombre)}</b> · ${esc(state.model[proposal.modelo].nombre)} · ${esc(proposal.fecha||"18/02/2024")} · ${esc(proposal.hora)} h (Lima)</p><p>Origen propuesto ${coordText(proposal.a)} · Destino propuesto ${coordText(proposal.b)}</p>${summaryPlan(d.plan)}${d.referencia?`<p>Coordinación registrada · ${esc(d.referencia)}</p>`:""}${fileLink("permiso",d,"Permiso adjunto")}`:""}`}</section>`}</div><aside><section class="card"><span class="status">${esc(d.estado)}</span><h2>Solicitud de la microrred</h2>${metrics([["Carga",d.peso+" kg"],["Salida solicitada",(d.fecha||"18/02/2024")+" · "+d.hora+" h"]])}<p>Partida sugerida · ${d.a?coordText(d.a):"A confirmar por el operador"}<br>Entrega solicitada · ${coordText(d.b)}<br>Radio permitido · ${d.radio||300} m</p><p>Modelo solicitado · ${esc(state.model[d.modelo].nombre)}</p>${fileLink("adjunto",d,"Documento")}${d.observacion?`<p class="warn">${d.estado==="Rechazada"?"Motivo del rechazo":"Observación de la revisión"} · ${esc(d.observacion)}</p>${d.causa_tecnica?`<p>${esc(d.causa_tecnica)}</p>`:""}`:""}${role===chief&&d.estado==="Devuelta"?link(href("editar",id),"Corregir y reenviar",""):""}${role===chief&&d.estado==="Pendiente de aprobación"?action("approve","Aprobar propuesta final")+'<details><summary>Pedir un ajuste al operador</summary><label>Motivo<textarea id="adjustNote" maxlength="500"></textarea></label>'+action("adjust","Solicitar ajuste","secondary")+'</details>':""}${role===pilot&&d.estado==="Aprobada"?action("sync","Sincronizar dron simulado"):""}${role===pilot&&d.estado==="Sincronizada"?`<p class="good">Enlace simulado con ${esc(d.enlace?.nombre||state.drone[d.dron].nombre)} · ${d.plan.coords.length} puntos de ruta sincronizados.</p>`+action("start","Iniciar vuelo simulado"):""}<p id="err" class="error" role="alert"></p></section><section class="card"><h2>Historial de cálculos</h2><div id="calcHistory">${historyEntries(d.evaluaciones)}</div></section><section class="card"><h2>Historial de la misión</h2><ol>${d.historia.map(([ts,r,s,reason])=>`<li><b>${esc(s)}</b>${reason?"<p>"+esc(reason)+"</p>":""}<br><small>${esc(r)} · ${new Date(ts*1000).toLocaleTimeString("es-PE",{timeZone:"America/Lima"})}</small></li>`).join("")}</ol></section></aside></div>`;
const args=()=>({id,revision:d.revision});const mutate=async(op,extra={})=>{await post(op,{...args(),...extra});await render()};
button("adjust",()=>mutate("ajustar",{nota:val("adjustNote").trim()||rejectField("adjustNote","Describe el ajuste que solicitas.")}));button("approve",()=>mutate("aprobar"));button("sync",()=>mutate("sincronizar"));button("start",()=>mutate("iniciar"));
if(doReview){
refreshTimeLimit();if($("fecha"))$("fecha").addEventListener("input",refreshTimeLimit);
let generation=0;
function stale(){generation++;$("result").innerHTML="";$("preflight").hidden=true;$("checked").checked=false}
const ed=editor(d.a||places.Huaraz,d.b,()=>val("model"),stale,{b:d.b,radio:d.radio||300});
for(const k of ["fecha","hora","reserve","drone","model"].filter(k=>$(k)))$(k).oninput=()=>{stale();ed.draw()};
const inputs=()=>({...args(),...ed.points,modelo:val("model"),fecha:$("fecha")?val("fecha"):null,hora:val("hora"),reserva:+val("reserve"),dron:val("drone")});
let lastPlan;
button("evaluate",async()=>{
 checkDeparture();checkRoute(ed.points,state.model[val("model")].area);
 if(!val("hora"))rejectField("hora","Selecciona la hora de salida.");
 if(!val("reserve")||!$("reserve").validity.valid)rejectField("reserve","Introduce una reserva entre 5 y 80 %.");
 stale();const token=generation;$("result").textContent="Evaluando relieve, viento y energía…";
 let p;try{p=await post("evaluar",inputs())}catch(error){$("result").textContent=error.message;if(/salida|pronóstico/i.test(error.message))rejectField("hora",error.message);throw error}
 (d.evaluaciones??=[]).push(p.registro);$("calcHistory").innerHTML=historyEntries(d.evaluaciones);
 if(token!==generation)return;
 lastPlan=p;if(p.viable)$('sendProposal').textContent='Enviar ruta recomendada · '+p.ruta;$("result").innerHTML=summaryPlan(p,true);$("preflight").hidden=!p.viable;
 function displayRoute(c){
   ed.draw(c.coords,c.estado);$("result").querySelector(".route-weather").innerHTML=forecastPanel(c.meteorologia,c.ruta);
   $("terrain").caption.textContent="Trazado mostrado · "+c.ruta+" · "+c.estado;
 }
 displayRoute(p);
 for(const b of $("result").querySelectorAll("[data-route]"))b.onclick=()=>{displayRoute(p.alternativas[Number(b.dataset.route)]);$("terrain").scrollIntoView({block:"center"})};
 $("result").scrollIntoView({block:"nearest"});
});
button("sendProposal",async()=>{
 if(!$("checked").checked)rejectField("checked","Confirma la revisión de carga, equipo y espacio aéreo.");
 if(($("requirePermit").checked||lastPlan?.aerodromo_km<=15)&&!val("ref").trim()&&!$("permit").files.length)rejectField("ref","Introduce la referencia de coordinación o adjunta el permiso debajo.");
 await mutate("proponer",{...inputs(),revisado:true,pronostico:lastPlan?.meteorologia?.descarga,requiere:$("requirePermit").checked,referencia:val("ref"),permiso:await fileData("permit")});
});
button("decline",()=>mutate("rechazar",{nota:val("note").trim()||rejectField("note","Escribe la causa del rechazo para la microrred.")}));
button("return",()=>mutate("devolver",{nota:val("note").trim()||rejectField("note","Explica qué debe corregir el jefe.")}));
}
if(flying&&d.estado!=="Finalizada")timer=setInterval(async()=>{if(!$("flight"))return;tracking(d,true);if((Date.now()+clockOffset)/1000>=d.inicio+d.plan.total_min*60/state.factor){clearInterval(timer);await render()}},500)
}
async function render(){clearInterval(timer);const token=++seq;
const [page,tab,key]=(location.hash.slice(1)||"inicio").split("/");role=page==="jefe"?chief:page==="operador"?pilot:"";screen=tab||"solicitudes";id=key||"";
$("topnav").innerHTML=role?link("#roles","Cambiar rol","ghost"):`<span style="color:#c2eae5">Demo en Huaraz</span>`;
try{if(!role){if(page==="roles")choose();else home()}else{await refresh();if(token!==seq)return;if(screen==="nueva"&&role===chief)requestForm();else if(screen==="editar"&&role===chief&&state.request[id]?.estado==="Devuelta")requestForm(state.request[id]);else if(screen==="detalle"&&state.request[id])detail(state.request[id]);else if(screen==="drones"&&role===pilot)catalog(false);else if(screen==="modelos")catalog(true);else if(screen==="historial"){const rows=Object.entries(state.request).filter(([,r])=>r.evaluaciones?.length);main.innerHTML=nav()+title("Historial de cálculos","Abre una misión para revisar sus rutas, horarios y motivos.")+`<section class="card">${rows.length?rows.map(([key,r])=>`<div class="listrow"><div><b>${esc(r.contenido)}</b><p>${r.evaluaciones.length} cálculos · ${esc(r.estado)}</p></div>${link(href("detalle",key),"Ver historial")}</div>`).join(""):"<p>Aún no hay cálculos registrados.</p>"}</section>`;}else main.innerHTML=nav()+list(screen==="seguimiento");
if(!["nueva","editar","modelos","drones"].includes(screen)&&!(screen==="detalle"&&(state.request[id]?.inicio||role===pilot&&state.request[id]?.estado==="Solicitada"))){const previous=JSON.stringify(state.request);timer=setInterval(async()=>{try{const s=await fetchJSON("/api/estado");if(token===seq&&JSON.stringify(s.request)!==previous)await render()}catch{}},3000)}
}document.title=(main.querySelector("h1")?.textContent||"AYRNI")+" · AYRNI"}catch(ex){main.innerHTML=`<section class="card"><h1>No se pudo abrir la vista</h1><p>${esc(ex.message)}</p>${action("retry","Reintentar")}</section>`;button("retry",render)}}
window.addEventListener("hashchange",()=>{render().then(()=>{main.focus({preventScroll:true});window.scrollTo(0,0)})});render();
function camera(position,bearing,altitude){
const {x,y,z}=terrainGrid;
function bracket(axis,v){const i=Math.max(0,Math.min(axis.length-2,axis.findLastIndex(n=>n<=v)));return [i,Math.max(0,Math.min(1,(v-axis[i])/(axis[i+1]-axis[i])))]}
function height(p,q){const [i,t]=bracket(y,p),[j,f]=bracket(x,q);return (1-t)*((1-f)*z[i][j]+f*z[i][j+1])+t*((1-f)*z[i+1][j]+f*z[i+1][j+1])}
let bands="";for(let km=7;km>=.15;km-=.16){const line=[];for(let col=0;col<=48;col++){const angle=bearing+(col/48-.5)*1.4;const lat=position[0]+Math.cos(angle)*km/111.195,lon=position[1]+Math.sin(angle)*km/109.65;line.push(`${col*10},${52-(height(lat,lon)-altitude)/(km*1000)*270}`)}
bands+=`<polygon points="0,160 ${line.join(" ")} 480,160" fill="hsl(160,${15+km}%,${26+km*6}%)"/>`}
return `<div class="cam"><b>Cámara simulada · relieve frontal</b><svg viewBox="0 0 480 160" preserveAspectRatio="none" role="img" aria-label="Vista sintética del relieve en la dirección del vuelo"><rect width="480" height="160" fill="#c4e0ea"/>${bands}<path d="M218 78h14m16 0h14m-22-9v18" stroke="white" stroke-width="2"/></svg><small style="color:white">Reconstrucción del terreno · ${coordText(position)}</small></div>`}



