"""Pruebas del flujo compartido. No requiere conexión ni escribe en la demo."""
import os
from datetime import date,timedelta
import tempfile
import unittest
from unittest.mock import patch

import flujo

class WorkflowTest(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env=patch.dict(os.environ,CACHE_DIR=directory.name)
        env.start()
        self.addCleanup(env.stop)
        self.request=dict(rol="Jefe de microrred",tipo="Traslado médico",a=[-9.53,-77.53],
                          b=[-9.50,-77.54],fecha=str(date.today()+timedelta(days=1)),hora="12:15",contenido="Medicamentos",peso=.5,modelo="andino")

    def test_shared_drone_and_model(self):
        d=flujo.change("drone",dict(flujo.DRONE,tipo="Personalizado",nombre="Demo"))
        m=flujo.change("model",dict(nombre="Área local",motor="gfs",area=[-77.55,-77.52,-9.54,-9.49]))
        self.assertIn(d["id"],flujo.state()["drone"])
        params=dict(self.request,modelo=m["id"])
        flujo.change("crear",params)
        with self.assertRaises(ValueError):
            flujo.change("crear",dict(params,b=[-9.47,-77.54]))

    def test_invalid_mass_and_scope(self):
        with self.assertRaises(ValueError):
            flujo.change("drone",dict(flujo.DRONE,maximo=1))
        with self.assertRaises(ValueError):
            flujo.change("model",dict(nombre="Fuera de área",motor="mock",area=[-80,-77,-10,-9]))

    def test_correction_and_stale_write(self):
        key=flujo.change("crear",self.request)["id"]
        op=dict(rol="Operador",id=key,revision=1,nota="Precisar carga")
        with self.assertRaises(ValueError):
            flujo.change("aprobar",op)
        flujo.change("devolver",op)
        with self.assertRaises(ValueError):
            flujo.change("devolver",op)
        flujo.change("reenviar",dict(self.request,id=key,revision=2,peso=.4))
        item=flujo.state()["request"][key]
        self.assertEqual((item["peso"],item["estado"],len(item["historia"])),(.4,"Solicitada",3))

    def test_attachment_validation(self):
        import base64
        valid={"nombre":"ensayo.pdf","base64":base64.b64encode(b"%PDF-1.7 demo").decode()}
        key=flujo.change("crear",dict(self.request,adjunto=valid))["id"]
        self.assertEqual(flujo.state()["request"][key]["adjunto"],{"nombre":"ensayo.pdf"})
        with flujo.database() as db:
            self.assertEqual(flujo.get(db,key,"request")["adjunto"],valid)
        with self.assertRaises(ValueError):
            flujo.change("crear",dict(self.request,adjunto=dict(valid,base64="aGVsbG8=")))

    def test_cumira_wind_changes_the_route_decision(self):
        import numpy as np
        from datetime import datetime,timedelta
        axes=(np.linspace(-9.7,-9.3,70),np.linspace(-77.7,-77.4,35))
        static=dict(wrf_lats=axes[0],wrf_lons=axes[1],dem=np.full((70,35),3000.))
        start=datetime(2024,2,18,17)
        times=[(start+timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(3)]
        meteo=np.zeros((70,35,4))
        meteo[:,:,0]=55
        meteo[:,:,1]=282
        learned={t:meteo for t in times}
        model=dict(motor="cumira",area=flujo.AREA)
        with patch.object(flujo,"reference",return_value=(static,times,None)),patch.object(flujo.cumira,"predictions",return_value=(learned,"huella-de-prueba")):
            calm=flujo.evaluate(dict(self.request,fecha=None),model,flujo.DRONE,20)
            meteo[:,:,2]=25
            wind=flujo.evaluate(dict(self.request,fecha=None),model,flujo.DRONE,20)
        self.assertTrue(calm["viable"])
        self.assertFalse(wind["viable"])
        self.assertEqual(calm["commit"],flujo.cumira.COMMIT)
        self.assertEqual(calm["manifiesto"],"huella-de-prueba")

    def test_area_y_fecha_de_entrega(self):
        request=dict(self.request,a=None,radio=150)
        key=flujo.change("crear",request)["id"]
        item=flujo.state()["request"][key]
        self.assertIsNone(item["a"])
        with self.assertRaisesRegex(ValueError,"salida ya pasó"):
            flujo.change("crear",dict(request,fecha="2020-01-01"))
        with self.assertRaisesRegex(ValueError,"Radio permitido"):
            flujo.change("evaluar",dict(request,id=key,revision=1,rol="Operador",a=self.request["a"],b=[-9.51,-77.54]))
        flujo.change("rechazar",dict(id=key,revision=1,rol="Operador",nota="No hay un equipo disponible"))
        item=flujo.state()["request"][key]
        self.assertEqual(item["estado"],"Rechazada")
        self.assertEqual(item["historia"][-1][3],"No hay un equipo disponible")
