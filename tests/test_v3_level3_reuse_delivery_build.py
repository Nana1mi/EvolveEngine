from dataclasses import asdict
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from evolveengine.v3_level3_run import Run, WorkerResult


class DeliveryBuildReuseTests(TestCase):
    def setUp(self):
        self.run = Run.__new__(Run)
        self.build = WorkerResult('engine', 'develop_build', 'built', 1, None,
                                  'certified-build', {'build_mode': 'independent_cold'})
        self.run.builds = {'engine': self.build}
        self.run.qualified = {'engine': SimpleNamespace(build=self.build.evidence)}
        self.run.engines = {'engine': SimpleNamespace(digest='engine')}
        self.run.paired_timing = True
        self.run.e0 = SimpleNamespace(digest='baseline')
        self.run.scoring = 'business'
        self.run.frozen_e0_references = True
        self.run.is_certified_build = Mock(return_value={'certified': True})
        self.run.business_summary = Mock(return_value={'eligible_for_delivery': True})

    def test_regular_rebuild_reuses_the_same_build_identity(self):
        self.assertEqual(self.run._reusable_develop_build('engine'), self.build)
        self.assertEqual(asdict(self.run._reusable_develop_build('engine'))['evidence'], 'certified-build')

    def test_new_build_does_not_inherit_earlier_qualification(self):
        different = WorkerResult('engine', 'develop_build', 'built', 1, None,
                                 'new-build', {'build_mode': 'independent_cold'})
        self.run.builds['engine'] = different
        self.assertIsNone(self.run._reusable_develop_build('engine'))

    def test_requires_both_build_certification_and_delivery_qualification(self):
        self.run.is_certified_build.return_value = {'certified': False}
        self.assertIsNone(self.run._reusable_develop_build('engine'))
        self.run.is_certified_build.return_value = {'certified': True}
        self.run.business_summary.return_value = {'eligible_for_delivery': False}
        self.assertIsNone(self.run._reusable_develop_build('engine'))
