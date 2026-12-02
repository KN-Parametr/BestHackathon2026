from conftest import H, W, new_session, upload


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "adapter": "fake"}


def test_upload_valid(client, mp4_bytes):
    r = upload(client, mp4_bytes)
    assert r.status_code == 200
    b = r.json()
    assert (b["width"], b["height"]) == (W, H) and b["frame_count"] >= 1 and b["fps"] > 0 and b["video_id"]


def test_upload_rejects_bad_extension(client, mp4_bytes):
    assert upload(client, mp4_bytes, name="a.avi").status_code == 415


def test_upload_rejects_bad_content_type(client, mp4_bytes):
    assert upload(client, mp4_bytes, ctype="text/plain").status_code == 415


def test_upload_rejects_garbage_and_empty(client):
    r = upload(client, b"this is not a video at all")
    assert r.status_code == 400 and "detail" in r.json()
    assert upload(client, b"").status_code == 400
    assert not list((client.app.state.settings.upload_dir).glob("*"))  # nothing left behind


def test_upload_size_limit(make_client, mp4_bytes):
    c = make_client(max_upload_mb=1)
    assert upload(c, b"\0" * (1024 * 1024 + 1)).status_code == 413


def test_session_create_and_404(client, mp4_bytes):
    assert client.post("/sessions", json={"video_id": "0" * 32}).status_code == 404
    assert client.post("/sessions", json={"video_id": "../etc/passwd"}).status_code == 404
    assert new_session(client, mp4_bytes)


def test_delete_session(client, mp4_bytes):
    sid = new_session(client, mp4_bytes)
    assert client.delete(f"/sessions/{sid}").status_code == 204
    assert client.delete(f"/sessions/{sid}").status_code == 404
