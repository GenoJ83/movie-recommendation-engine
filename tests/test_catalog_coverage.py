from src.domain_extensions.catalog_coverage import catalog_coverage


def test_catalog_coverage():
    cov = catalog_coverage([["a", "b"], ["b", "c"]], {"a", "b", "c", "d"})
    assert cov == 0.75
