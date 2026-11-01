import asyncio

from forge_mcp.jobs import JobStore, resume_job


def test_create_update_get(tmp_path):
    store = JobStore(str(tmp_path / "jobs.json"))
    job = store.create(kind="veo", model="veo-3.0-fast-generate-001", prompt="a cat",
                       project="Proj", subpath=None, filename="cat")
    assert job["status"] == "running"
    store.update(job["id"], status="done", results=[{"url": "https://x/y.mp4"}])
    got = store.get(job["id"])
    assert got["status"] == "done" and got["results"][0]["url"] == "https://x/y.mp4"


def test_persistence_roundtrip(tmp_path):
    path = str(tmp_path / "jobs.json")
    s1 = JobStore(path)
    job = s1.create(kind="veo", model="m", prompt="p", project=None, subpath=None, filename=None)
    s1.update(job["id"], operation_name="operations/abc")
    s2 = JobStore(path)  # fresh load from disk
    got = s2.get(job["id"])
    assert got["operation_name"] == "operations/abc"
    assert got["status"] == "running"


def test_mark_interrupted_without_operation(tmp_path):
    path = str(tmp_path / "jobs.json")
    s1 = JobStore(path)
    a = s1.create(kind="veo", model="m", prompt="p", project=None, subpath=None, filename=None)
    b = s1.create(kind="veo", model="m", prompt="p2", project=None, subpath=None, filename=None)
    s1.update(b["id"], operation_name="operations/xyz")
    s2 = JobStore(path)
    resumable = s2.mark_interrupted()
    assert s2.get(a["id"])["status"] == "failed"          # no operation name -> lost
    assert [j["id"] for j in resumable] == [b["id"]]       # has operation -> caller resumes


def test_running_count(tmp_path):
    store = JobStore(str(tmp_path / "jobs.json"))
    a = store.create(kind="veo", model="m", prompt="p", project=None, subpath=None, filename=None)
    store.create(kind="veo", model="m", prompt="p2", project=None, subpath=None, filename=None)
    assert store.running_count() == 2
    store.update(a["id"], status="done")
    assert store.running_count() == 1


def test_get_unknown(tmp_path):
    store = JobStore(str(tmp_path / "jobs.json"))
    assert store.get("nope") is None


def _running(tmp_path, kind):
    store = JobStore(str(tmp_path / "jobs.json"))
    job = store.create(kind=kind, model="m", prompt="p", project="P", subpath=None, filename=None)
    store.update(job["id"], operation_name="provider-id")
    return store, store.get(job["id"])


def test_resume_job_goes_to_the_provider_that_owns_the_id(tmp_path):
    store, job = _running(tmp_path, "replicate")
    called = []

    async def replicate(j):
        called.append(("replicate", j["operation_name"]))

    async def veo(j):
        called.append(("veo", j["operation_name"]))

    asyncio.run(resume_job(job, {"veo": veo, "replicate": replicate}, store))
    assert called == [("replicate", "provider-id")]
    assert store.get(job["id"])["status"] == "running"


def test_resume_job_fails_readably_when_the_kind_cannot_resume(tmp_path):
    store, job = _running(tmp_path, "animate-sprite")
    asyncio.run(resume_job(job, {}, store))
    got = store.get(job["id"])
    assert got["status"] == "failed"
    assert "animate-sprite" in got["error"] and "provider-id" in got["error"]


def test_resume_job_records_a_provider_failure(tmp_path):
    store, job = _running(tmp_path, "veo")

    async def veo(j):
        raise ValueError("boom")

    asyncio.run(resume_job(job, {"veo": veo}, store))
    assert store.get(job["id"])["error"] == "boom"
