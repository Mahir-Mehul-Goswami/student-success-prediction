"""Methodological and integration checks. Run from project root."""
import unittest, tempfile, zipfile, sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research import load_data, synthetic_data, STAGES, SEM2, UNCERTAIN, CLASSES, probabilities, bootstrap
from app import Dashboard

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dash=Dashboard('outputs/research')

    def test_real_loader_bom_and_headers(self):
        d,p=load_data('data/reference_uci.zip')
        self.assertEqual(len(d),4424);self.assertIn('Marital status',d)
        self.assertIn('Daytime/evening attendance',d);self.assertEqual(set(d.Target),set(CLASSES))
        self.assertEqual(len(p['sha256']),64)

    def test_missing_file_never_uses_synthetic_data(self):
        with self.assertRaises(FileNotFoundError):load_data('/does/not/exist.zip')

    def test_missing_schema_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bad.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('data.csv','Target,wrong\nDropout,1')
            with self.assertRaises(ValueError):load_data(p)

    def test_synthetic_mode_is_explicit(self):
        d,p=synthetic_data(200)
        self.assertEqual(p['source'],'SYNTHETIC_DEMO_ONLY');self.assertEqual(len(d),200)
        self.assertEqual(set(d.Target),set(CLASSES))

    def test_no_forbidden_feature_affects_prediction(self):
        for stage,b in self.dash.bundles.items():
            x=b['reference'].head(4).copy();p=probabilities(b['model'],x)
            for c in SEM2+UNCERTAIN+(['Curricular units 1st sem (grade)'] if stage=='Enrolment' else []):x[c]=999999
            np.testing.assert_allclose(p,probabilities(b['model'],x))
            self.assertFalse(set(b['features'])&set(SEM2+UNCERTAIN))

    def test_shared_test_population(self):
        d=self.dash.preds
        for stage in STAGES:
            self.assertEqual(set(d[d.stage==stage].row_id),set(d.row_id))
        split=pd.read_csv(self.dash.root/'tables/split_membership.csv')
        self.assertEqual(set(split[split.partition=='test'].row_id),set(d.row_id))
        self.assertTrue(set(split[split.partition=='train'].row_id).isdisjoint(d.row_id))

    def test_single_and_batch_consistency(self):
        for stage,b in self.dash.bundles.items():
            for variant in ['Primary CV winner','Calibrated secondary']:
                t=self.dash.template(stage);msg,fig,single=self.dash.single(stage,variant,t)
                frame=pd.DataFrame([dict(zip(t.Feature,t.Value))]);batch=self.dash.predict_frame(frame,stage,variant)
                np.testing.assert_allclose(single[[f'P({c})' for c in CLASSES]],batch[[f'P({c})' for c in CLASSES]])
                self.assertAlmostEqual(sum(single[f'P({c})'].iloc[0] for c in CLASSES),1)
                self.assertIn('uncertain',msg);self.assertEqual(len(fig.data),1)

    def test_ui_rejects_missing_unseen_and_inconsistent_input(self):
        b=self.dash.bundles['Enrolment'];x=b['reference'].head(1).copy()
        with self.assertRaises(ValueError):self.dash.validate_input(x.drop(columns=['Gender']),'Enrolment')
        x['Gender']=999
        with self.assertRaises(ValueError):self.dash.validate_input(x,'Enrolment')
        x=self.dash.bundles['First semester']['reference'].head(1).copy()
        x['Curricular units 1st sem (approved)']=x['Curricular units 1st sem (enrolled)']+1
        with self.assertRaises(ValueError):self.dash.validate_input(x,'First semester')

    def test_csv_roundtrip_and_batch_download(self):
        for stage in STAGES:
            p=self.dash.example_file(stage)
            df,path,status=self.dash.batch(p,stage,'Primary CV winner')
            self.assertEqual(len(df),3);self.assertTrue(Path(path).exists());self.assertIn('3 records',status)

    def test_bootstrap_identical_predictions_have_zero_paired_difference(self):
        d=self.dash.preds;d=d[(d.stage=='Enrolment')&(d.model==self.dash.meta['selected_models']['Enrolment'])]
        p=d[list(CLASSES)].to_numpy();rows=bootstrap(d.actual,p,p,repeats=20)
        for r in rows:self.assertEqual((r['estimate'],r['lower'],r['upper']),(0,0,0))

    def test_baseline_and_sparse_reporting(self):
        d=self.dash.preds;d=d[d.model=='Majority baseline']
        for stage in STAGES:self.assertEqual(d[d.stage==stage].predicted.nunique(),1)
        g=pd.read_csv(self.dash.root/'tables/subgroup_errors.csv')
        for name,den in [('FNR','actual_dropouts'),('FPR','actual_other')]:
            sparse=(g.n<30)|(g[den]<10);self.assertTrue(g.loc[sparse,name].isna().all())

    def test_gradio_app_builds(self):
        app=self.dash.build();self.assertGreater(len(app.config['components']),20)
        names=[d.get('api_name') for d in app.config['dependencies']]
        self.assertIn('predict_student',names);self.assertIn('predict_batch',names)

if __name__=='__main__':unittest.main(verbosity=2)
