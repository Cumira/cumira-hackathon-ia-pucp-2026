const assert=require('node:assert/strict');
const {chromium}=require('playwright-core');
const AxeBuilder=require('@axe-core/playwright').default;
(async()=>{
  const host=process.argv[2];
  if(!host)throw Error('Indica la URL de una instancia de prueba');
  const browser=await chromium.launch({channel:'msedge',headless:true});
  try {
    const one=await browser.newContext(),two=await browser.newContext();
    const j=await one.newPage(),o=await two.newPage(),errors=[];
    for(const p of [j,o])p.on('pageerror',e=>errors.push(e.message));
    async function scan(p,label){
      const r=await new AxeBuilder({page:p}).withTags(['wcag2a','wcag2aa','wcag21aa','wcag22aa']).analyze();
      assert.deepEqual(r.violations.map(v=>[v.id,v.nodes.map(n=>n.target)]),[],label);
    }
    await j.goto(host);await scan(j,'Portada');
    await j.getByText('Usar AYRNI').click();await scan(j,'Roles');
    await j.getByText('Entrar como jefe').click();await j.getByText('Nueva solicitud').click();
    await j.setViewportSize({width:390,height:844});
    await j.locator('#themeSwitch').click();
    assert.equal(await j.locator('html').getAttribute('data-theme'),'dark');
    await j.reload();
    assert.equal(await j.locator('html').getAttribute('data-theme'),'dark');
    await j.getByText('Enviar al operador').click();
    assert.equal(await j.evaluate(()=>document.activeElement.id),'setb');
    await j.locator('#kg').fill('99');
    await j.locator('#estimatedDrone').getByText('La carga supera la capacidad de toda la flota.').waitFor();
    await j.locator('#kg').fill('5');
    await j.getByText('Ubicar por localidad o coordenadas').click();
    await j.locator('#vala').fill('-9.579,-77.619');
    await j.locator('#vala').press('Tab');
    await j.locator('#valb').fill('-9.441,-77.451');
    await j.locator('#valb').press('Tab');
    await j.locator('#estimatedDrone').getByText('Ningún dron con capacidad para esta carga alcanza la distancia estimada.').waitFor();
    await j.locator('#kg').fill('0.5');
    await scan(j,'Formulario oscuro móvil');
    await j.locator('#themeSwitch').click();
    await j.setViewportSize({width:1366,height:900});
    await j.locator('#seta').click();
    const terrain=j.locator('#terrain');
    for(const coords of [[-9.534568,-77.529311],[-9.483906,-77.539745]]){
      const position=await terrain.evaluate((el,p)=>{const {x,y}=el.viewer.latLngToContainerPoint(p);return {x,y}},coords);
      await terrain.click({position});
    }
    await j.locator('#cargo').fill('Kit de verificación '+Date.now());
    await scan(j,'Formulario');await j.getByText('Enviar al operador').click();
    await j.waitForURL('**/#jefe/detalle/*');const id=j.url().split('/').pop();
    await o.goto(host+'/#operador/detalle/'+id);
    await o.locator('#note').fill('Confirmar el embalaje');
    await o.locator('#return').click();await j.getByText('Corregir y reenviar').click();
    await j.locator('#kg').fill('0.45');await j.getByText('Enviar al operador').click();
    await o.reload();
    await o.getByText('Ubicar por localidad o coordenadas').click();
    await o.locator('#valb').fill('-9.510,-77.535');await o.locator('#valb').press('Tab');
    await o.locator('#setb-error').filter({hasText:'dentro'}).waitFor();
    await o.locator('#valb').fill('-9.4840,-77.5397');await o.locator('#valb').press('Tab');
    await o.locator('#drone').selectOption('brigada');
    await o.locator('#evaluate').click();
    await o.locator('#result').getByText('Ninguna ruta viable para esta salida').waitFor();
    assert.match(await o.locator('#result').innerText(),/kg|Wh|m\/s/);
    await o.locator('#result [data-route]').first().click();
    await o.reload();
    await o.locator('#calcHistory summary').filter({hasText:'Sin ruta viable'}).waitFor();
    await o.locator('#drone').selectOption('regional');await o.locator('#evaluate').click();
    await o.locator('#result .wx-panel').getByText('Punto intermedio').waitFor();await o.locator('#preflight').waitFor();await scan(o,'Evaluación');
    await o.locator('#sendProposal').click();await o.locator('#err').filter({hasText:'revisión'}).waitFor();
    await o.locator('#checked').check();await o.locator('#requirePermit').check();
    await o.locator('#sendProposal').click();await o.locator('#err').filter({hasText:'coordinación'}).waitFor();
    await o.locator('#ref').fill('SIM-QA');await o.locator('#sendProposal').click();
    await j.locator('#approve').waitFor();let item=(await (await j.request.get(host+'/api/estado')).json()).request[id];
    const early=await o.request.post(host+'/api/iniciar',{data:{rol:'Operador',id,revision:item.revision}});assert.equal(early.status(),422);
    await j.locator('#approve').click();await o.locator('#sync').click();await o.locator('#start').click();
    await o.getByText('Cámara simulada').waitFor();await j.getByText('Seguimiento del vuelo').waitFor();
    await scan(o,'Telemetría');await j.setViewportSize({width:320,height:720});
    assert(await j.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await scan(j,'Seguimiento móvil');
    await o.locator('#flight').getByText(/Finalizada/).first().waitFor({timeout:90000});await o.reload();
    await o.getByText('Historial de la misión').waitFor();item=(await (await o.request.get(host+'/api/estado')).json()).request[id];
    assert.equal(item.estado,'Finalizada');assert.equal(item.evaluaciones.length,2);assert.equal(item.evaluaciones[0].resultado.viable,false);assert.equal(item.evaluaciones[1].resultado.viable,true);assert.equal(item.historia.length,8);assert.deepEqual(errors,[]);
    console.log('Dos sesiones independientes, devolución, reenvío, bloqueo de despegue, coordinación, aprobación, sincronización, seguimiento y finalización verificados. Siete comprobaciones con axe, incluidos formulario oscuro móvil, alertas de carga y alcance, cálculo descartado e historial persistente.');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});



