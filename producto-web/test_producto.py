import json
from datetime import datetime,timedelta,timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from datos import check_series,forecast,window,mock_fields
from rutas import astar,resample,risk
from simular import classify,mission,HOSPITAL,MARCAC


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.fields=np.zeros((5,5,4))
        self.fields[:,:,0]=60
        self.fields[:,:,1]=285
        self.dem=np.zeros((5,5))
        self.axes=(np.arange(5.)*.027,np.arange(5.)*.027)
        self.origin=[0,0]
        self.dest=[.108,.108]
        self.clock=datetime(2024,2,18,12)

    def route(self):
        return astar(self.fields,self.dem,self.axes,self.origin,self.dest)

    def test_ice_and_wind_boundaries(self):
        self.fields[0,0]=[85,272,0,0]
        self.fields[1,0]=[85,273.15,0,0]
        self.fields[2,0]=[70,285,12,0]
        np.testing.assert_equal(risk(self.fields,self.dem,12,5000)[:3,0],[2,1,2])

    def test_obstacle(self):
        self.fields[2,2,2]=15
        route=self.route()
        self.assertTrue(len(route)>2)
        self.assertFalse(np.any(np.all(route==[.054,.054],axis=1)))

    def test_disconnected_destination(self):
        self.fields[2,:,2]=15
        self.assertIsNone(self.route())

    def test_no_diagonal_corner_cut(self):
        self.fields[0,1,2]=self.fields[1,0,2]=12
        self.assertIsNone(self.route())

    def test_budget(self):
        for value,label in [(19.99,"Descartada"),(20,"Precaución"),(29.99,"Precaución"),(30,"Favorable en simulación")]:
            self.assertEqual(classify(value,False)[0],label)

    def test_no_weather(self):
        r=mission(self.clock,lambda t,p:None,lambda p:3200,.7,1)
        self.assertEqual(r["estado"],"Datos insuficientes")

    def test_roundtrip_and_profiles(self):
        run=lambda health:mission(self.clock,lambda t,p:[50,285,0,0],lambda p:3100,.7,health)
        full,worn=run(1),run(.8)
        self.assertGreater(full["reserva_pct"],worn["reserva_pct"])
        self.assertGreater(full["total_min"],full["ida_min"]+3)
        self.assertEqual({p["tramo"] for p in full["perfil_tramo"]},{"ida","regreso"})

    def test_window(self):
        t=["2024021810","2024021811","2024021812"]
        x=np.zeros((3,17,13,4))
        self.assertEqual(window(x,t,self.clock).shape,(3,17,13,4))
        with self.assertRaises(ValueError):
            window(x,[t[0],"2024021809",t[2]],self.clock)
        x[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):
            window(x,t,self.clock)

    def test_orientation(self):
        lat,lon=self.axes
        f=self.fields.copy()
        f[:,:,1]=lat[:,None]
        out=resample(f[::-1],(lat[::-1],lon),self.axes)
        np.testing.assert_allclose(out,f)

    def test_forecast_cache_failure(self):
        stamp=datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
        t=np.array([(stamp+timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(24)])
        x=np.zeros((24,17,13,4))
        with TemporaryDirectory() as d:
            folder=Path(d)
            with patch("datos.download",return_value=(x,t)):
                self.assertIn("Descarga",forecast({},folder)[2]["estado"])
            with patch("datos.download",side_effect=OSError("offline")):
                self.assertIn("reciente",forecast({},folder)[2]["estado"])
                path=folder/"gfs-24.npz"
                meta=dict(descarga_utc=(stamp-timedelta(days=1)).isoformat(),inicio=str(t[0]),fin=str(t[-1]))
                np.savez(path,X=x,times=t,metadata=json.dumps(meta))
                self.assertIn("fallo",forecast({},folder)[2]["estado"])

    def test_shape_and_time_gaps(self):
        with self.assertRaises(ValueError):
            check_series(np.zeros((2,17,13,4)),["2024021810","2024021812"])

    def test_mock_contract_without_wrf_target(self):
        static=dict(gfs_lats=np.linspace(5,-5,17),gfs_lons=np.linspace(0,5,13),
                    wrf_lats=np.linspace(-4,4,70),wrf_lons=np.linspace(1,4,35),dem=np.zeros((70,35)))
        x=np.zeros((3,17,13,4))
        x[:,:,:,0]=110
        x[:,:,:,1]=280
        out=mock_fields(x,static)
        self.assertEqual(out.shape,(70,35,4))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:,:,0],100)
        np.testing.assert_allclose(out[:,:,1],280)

    def test_payload_limits(self):
        result=mission(self.clock,lambda t,p:[55,280,1,0],lambda p:3100,2.0,1)
        self.assertEqual(result["estado"],"Descartada")


if __name__=="__main__":
    unittest.main()

