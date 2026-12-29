from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from CIMS.readers import helpers


class ModelCsvTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(helpers.clear_scannable_cache)
        self.root = Path(directory.name)

    def test_mixed_separators_in_one_model(self):
        (self.root / "a.csv").write_text(
            "Branch,Region,Sector,Parameter,Target,Year,Value\n"
            "A,QC,Industry,label,,2025,oil;gas\n"
        )
        (self.root / "b.csv").write_text(
            "Branch;Region;Sector;Parameter;Target;Year;Value\n"
            'B;QC;Transport;label;;2025;"bus, car; train"\n'
            "B;QC;Transport;label;;2030;future\n",
            encoding="utf-8-sig",
        )
        paths, health = helpers.collect_base_files(str(self.root), ".")
        self.assertEqual(health[0][helpers.COL_UNREADABLE], 0)
        pairs, _ = helpers._coverage_data(paths, set(paths))
        self.assertEqual(pairs, {("QC", "Industry"), ("QC", "Transport")})
        data = helpers.filter_model_data(paths, ["QC"], [], [2025], ["Branch"])
        self.assertEqual(data["Value"].tolist(), ["oil;gas", "bus, car; train"])

    def test_excluded_region_in_semicolon_file(self):
        path = self.root / "regions.csv"
        path.write_text(
            "Branch;Region;Sector;Parameter;Target;Year;Value\n"
            "CA.BC;BC;;competition;;;Region\n"
            "CA;;;service_request;CA.BC;;1\n"
            "CA.QC;QC;;competition;;;Region\n"
        )
        data = helpers.filter_model_data([str(path)], ["QC"], [], [2025], ["Branch"])
        self.assertEqual(data["Branch"].tolist(), ["CA.QC"])

    def test_missing_required_columns_still_reported(self):
        path = self.root / "incomplete.csv"
        path.write_text("Branch;Region;Sector;Year\nA;QC;Industry;2025\n")
        _, health = helpers.collect_base_files(str(self.root), ".")
        self.assertEqual(health[0]["unreadable_paths"], [path])
