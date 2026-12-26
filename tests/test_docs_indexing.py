"""Canonical URL and sitemap contracts of the documentation indexing extension.

Adapted from ``QuantInvestStrats/src/qis/tests/documentation_indexing_test.py`` (MIT License,
Copyright (c) Artur Sepp; notice retained). factorlasso consolidates the moving Read the Docs
aliases under their own version URLs.
"""

import runpy
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

EXTENSION = Path(__file__).resolve().parents[1] / "docs" / "_ext" / "factorlasso_indexing.py"
if not EXTENSION.is_file():
    pytest.skip("Documentation sources are not shipped in the wheel.", allow_module_level=True)
SEO = runpy.run_path(str(EXTENSION))
BASE = "https://factorlasso.readthedocs.io/en/latest/"
LOC = ".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc"


def make_app(tmp_path, *, base=BASE, builder="html"):
    """Make a small HTML-builder contract for dependency-free source tests."""
    return SimpleNamespace(
        config=SimpleNamespace(html_baseurl=base),
        builder=SimpleNamespace(name=builder, get_target_uri=lambda name: name + ".html"),
        env=SimpleNamespace(found_docs={
            "index", "sparse_factor_model", "api",
            "search", "genindex", "py-modindex", "_modules/factorlasso/cv",
        }),
        outdir=str(tmp_path),
    )


@pytest.mark.parametrize(("base", "expected_base"), [
    (BASE, BASE),
    (BASE.rstrip("/"), BASE),
    (BASE.replace("/latest/", "/stable/"), BASE.replace("/latest/", "/stable/")),
    (BASE.replace("/latest/", "/0.20.0/"), BASE.replace("/latest/", "/0.20.0/")),
])
def test_homepage_canonical_and_sitemap_preserve_version_urls(tmp_path, base, expected_base):
    """Keep stable, latest and numbered release URLs separate."""
    app = make_app(tmp_path, base=base)
    context = {"pageurl": base.rstrip("/") + "/index.html"}
    SEO["set_canonical_url"](app, "index", "page.html", context, None)
    SEO["write_sitemap"](app, None)
    locations = ElementTree.parse(tmp_path / "sitemap.xml").findall(LOC)
    assert context["pageurl"] == expected_base
    assert {node.text for node in locations} == {
        expected_base, expected_base + "sparse_factor_model.html", expected_base + "api.html",
    }


@pytest.mark.parametrize("builder,base,exception", [
    ("latex", BASE, None), ("linkcheck", BASE, None), ("html", "", None),
    ("html", BASE, RuntimeError("failed build")),
])
def test_no_sitemap_for_failed_or_non_html_builds(tmp_path, builder, base, exception):
    """Never create crawler metadata for failed, relative-only or non-HTML output."""
    SEO["write_sitemap"](make_app(tmp_path, builder=builder, base=base), exception)
    assert not (tmp_path / "sitemap.xml").exists()


def test_sitemap_includes_unchanged_pages_on_incremental_builds(tmp_path):
    """Use all found documents, not only pages rendered in the current incremental build."""
    app = make_app(tmp_path)
    app.env.found_docs.add("unchanged")
    SEO["write_sitemap"](app, None)
    initial = (tmp_path / "sitemap.xml").read_bytes()
    assert b"unchanged.html" in initial
    SEO["write_sitemap"](app, None)
    assert (tmp_path / "sitemap.xml").read_bytes() == initial


def test_real_sphinx_theme_uses_the_same_urls_as_the_sitemap(tmp_path):
    """Exercise Sphinx events and rendered canonical tags when the docs extra is installed."""
    pytest.importorskip("sphinx")
    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(EXTENSION.parent)!r})\n"
        "extensions = ['factorlasso_indexing']\n"
        f"html_baseurl = {BASE.replace('/latest/', '/stable/')!r}\n"
        "project = 'Indexing test'\n",
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "Home\n====\n\n.. toctree::\n\n   method\n", encoding="utf-8"
    )
    (source / "method.rst").write_text("Method\n======\n\nA distinct method.\n", encoding="utf-8")
    output = tmp_path / "html"
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "-b", "html", str(source), str(output)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    class Canonicals(HTMLParser):
        """Collect the browser-visible canonical link declarations."""

        def __init__(self):
            super().__init__()
            self.urls = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "link" and attrs.get("rel") == "canonical":
                self.urls.append(attrs["href"])

    stable = BASE.replace("/latest/", "/stable/")
    expected = {"index": stable, "method": stable + "method.html"}
    for name, url in expected.items():
        parser = Canonicals()
        parser.feed((output / f"{name}.html").read_text(encoding="utf-8"))
        assert parser.urls == [url]
    tree = ElementTree.parse(output / "sitemap.xml")
    assert {node.text for node in tree.findall(LOC)} == set(expected.values())

PACKAGE = 'factorlasso'


def test_generated_navigation_uses_real_exports_and_is_deterministic(tmp_path):
    """Reject invented exports and keep generated navigation stable across reruns."""
    package = __import__(PACKAGE)
    names = SEO['public_api_names']()
    assert names and names == sorted(set(names))
    assert all(hasattr(package, name) for name in names)
    app = make_app(tmp_path)
    name = names[0]
    app.config.release = '1.2.3'
    app.env.titles = {}
    app.env.get_domain = lambda domain: SimpleNamespace(get_objects=lambda: [
        (PACKAGE + '.' + name, name, 'class', 'index', 'real-anchor', 1),
        (PACKAGE + '.invented_export', 'invented_export', 'class', 'index', 'fake', 1),
    ])
    SEO['write_llms'](app, None)
    initial = (tmp_path / 'llms.txt').read_bytes()
    api = (tmp_path / 'llms-api.txt').read_text(encoding='utf-8')
    assert 'invented_export' not in api
    assert PACKAGE + '.' + name in api and '#real-anchor' in api
    assert '_modules/' not in initial.decode() and 'search.html' not in initial.decode()
    assert 'llms-api.txt' in initial.decode()
    SEO['write_llms'](app, None)
    assert (tmp_path / 'llms.txt').read_bytes() == initial
    assert (tmp_path / 'llms-api.txt').read_text(encoding='utf-8') == api


@pytest.mark.parametrize('builder,base,exception', [
    ('latex', BASE, None), ('html', '', None), ('html', BASE, RuntimeError('failed')),
])
def test_failed_and_non_html_builds_publish_no_llm_index(tmp_path, builder, base, exception):
    """Publish indexes only for successful HTML builds with an absolute base URL."""
    SEO['write_llms'](make_app(tmp_path, builder=builder, base=base), exception)
    assert not (tmp_path / 'llms.txt').exists()
    assert not (tmp_path / 'llms-api.txt').exists()


@pytest.mark.parametrize('channel,label', [
    ('stable', 'Released'), ('latest', 'Development'), ('v2.10.3', 'Version-specific'),
])
def test_release_navigation_links_verified_channels(tmp_path, channel, label):
    """Link channel roots rather than guessing that the same page exists in both."""
    base = BASE.replace('/latest/', '/' + channel + '/')
    app = make_app(tmp_path, base=base)
    app.config.release = '2.10.3'
    context = {'body': '<p>Page</p>'}
    SEO['set_release_navigation'](app, 'index', 'page.html', context, None)
    assert f"{label} documentation · 2.10.3" in context['body']
    for slug in ("latest", "stable"):
        assert f'href="https://factorlasso.readthedocs.io/en/{slug}/"' in context['body']
    version_link = 'href="https://factorlasso.readthedocs.io/en/v2.10.3/"'
    assert (version_link in context['body']) == (channel != 'latest')
    assert 'v1.0.4' not in context['body']
    assert f'href="{base}llms.txt"' in context['body']
    assert context['body'].endswith('<p>Page</p>')


@pytest.mark.parametrize("version", ["1.4.1", "2.10.3"])
@pytest.mark.parametrize("channel", ["stable", "v{version}", "{version}"])
def test_homepage_links_match_the_build_version(tmp_path, version, channel):
    """Pin source guides, scripts and release notes without changing citations or history."""
    app = make_app(tmp_path, base=BASE.replace("latest", channel.format(version=version)))
    app.config.release = version
    source = [(EXTENSION.parents[1] / "index.md").read_text(encoding="utf-8")]
    SEO["link_homepage_release"](app, "index", source)
    home = source[0]
    fragment = "whats-new-in-" + version.replace(".", "")
    assert f"[What's new in {version}](#{fragment})" in home
    assert f"## What's new in {version}\n" in home
    for guide in ("linear_model/", "priors/", ""):
        assert f"/blob/v{version}/src/factorlasso/{guide}README.md)" in home
    assert f"/tree/v{version}/examples)" in home
    assert f"/releases/tag/v{version})" in home
    assert f"readthedocs.io/en/v{version}/)" in home
    assert "/en/stable/)" in home and "/blob/main/CITATION.cff)" in home
    assert "/tree/v1.0.4/examples)" in home


@pytest.mark.parametrize("version, channel", [
    ("2.0.0.dev1", "stable"), ("<unsafe>", "stable"),
    ("1.5.0", "latest"), ("1.5.0", "preview"), ("1.5.0", "v1.4.2"),
])
def test_untagged_builds_keep_portable_links(tmp_path, version, channel):
    """An untagged build must not manufacture a numbered documentation URL."""
    app = make_app(tmp_path, base=BASE.replace("latest", channel))
    app.config.release = version
    context = {"body": ""}
    SEO["set_release_navigation"](app, "index", "page.html", context, None)
    assert f"/en/v{version}/" not in context["body"]
    assert "<unsafe>" not in context["body"]
    assert "/en/stable/" in context["body"]
    original = (EXTENSION.parents[1] / "index.md").read_text(encoding="utf-8")
    source = [original]
    SEO["link_homepage_release"](app, "index", source)
    assert source == [original]


def test_stale_api_inventory_fails_closed(monkeypatch):
    """A misspelled or removed declared export must stop index generation."""
    import json

    package = __import__(PACKAGE)
    if PACKAGE == 'optimalportfolios':
        inventory = {'symbols': {'docs/index.md': ['invented_export']}, 'external_symbols': {}}
        monkeypatch.setattr(json, 'loads', lambda *args, **kwargs: inventory)
    else:
        monkeypatch.setattr(package, '__all__', [*package.__all__, 'invented_export'])
    with pytest.raises(ValueError, match='invented_export'):
        SEO['public_api_names']()
