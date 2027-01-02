"""The download command: only the wanted part, checksums, continued downloads."""
import functools
import http.server
import json
import threading

import pytest

from cityrep.download import checksum, download, write_index


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "host"
    cards = {"city": {"gdp": {}, "lst": {}}, "global": {"population": {}, "road_density": {"part_of": "population"}}}
    files = {"tasks.json": json.dumps(cards), "city/gdp/london.parquet": "a" * 5000, "city/lst/london.parquet": "b", "global/population/JAM.parquet": "c", "global/road_density/JAM.parquet": "d",
             "embeddings/city/m/model.json": "{}", "embeddings/city/m/gdp/london.npy": "e", "embeddings/city/n/model.json": "{}", "embeddings/global/m/model.json": "{}", "embeddings/global/m/population/JAM.npy": "f", "raw/weights/m.pth": "g"}
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    write_index(root)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def names(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def test_labels_only_by_default(server, tmp_path):
    download(tmp_path / "data", url=server)
    assert names(tmp_path / "data") == ["city/gdp/london.parquet", "city/lst/london.parquet", "tasks.json"]


def test_parts_and_models(server, tmp_path):
    download(tmp_path / "a", tasks=["gdp"], models=["m"], url=server)
    assert names(tmp_path / "a") == ["city/gdp/london.parquet", "embeddings/city/m/gdp/london.npy", "embeddings/city/m/model.json", "tasks.json"]
    download(tmp_path / "b", scopes=["global"], tasks=["road_density"], models=["all"], url=server)  # uses the vectors of the population units
    assert names(tmp_path / "b") == ["embeddings/global/m/model.json", "embeddings/global/m/population/JAM.npy", "global/road_density/JAM.parquet", "tasks.json"]


def test_raw_files_only_if_wanted(server, tmp_path):
    download(tmp_path / "data", tasks=["lst"], raw=True, url=server)
    assert names(tmp_path / "data") == ["city/lst/london.parquet", "raw/weights/m.pth", "tasks.json"]


def test_a_damaged_or_partial_file_is_replaced(server, tmp_path):
    root = tmp_path / "data"
    download(root, url=server)
    good = checksum(root / "city/gdp/london.parquet")
    (root / "city/gdp/london.parquet").write_text("x")
    (root / "city/gdp/london.parquet.part").write_text("wrong")
    download(root, url=server)
    assert checksum(root / "city/gdp/london.parquet") == good and not list(root.rglob("*.part"))


def test_wrong_content_is_an_error(server, tmp_path):
    index = json.loads((tmp_path / "host/files.json").read_text())
    index["city/lst/london.parquet"][1] = "0" * 64
    (tmp_path / "host/files.json").write_text(json.dumps(index))
    with pytest.raises(OSError):
        download(tmp_path / "data", url=server)
