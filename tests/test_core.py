"""Hashing, configuration, the API description, and the HTTP client."""

from __future__ import annotations

import httpx
import pytest

from msalib.client import Client, api_error_from
from msalib.config import (
    Config,
    Credentials,
    GlobalOptions,
    Library,
    Settings,
    normalize_url,
    resolve_settings,
)
from msalib.errors import ApiError, ConfigError, NotSupported, TLSError, TransportError, UsageError
from msalib.hashing import is_seq_hash, normalize_sequence, read_fasta, sequence_hash

from .conftest import BASE, load_spec_doc

# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------

# The hash a live library reports for this sequence.
GOLDEN = ("MKTAYIAKQR", "0b2b6b8411d220f8648b67b5f839a4336470f4fc93d9604009a1cb3a093ae29e")


def test_hash_matches_the_library():
    assert sequence_hash(GOLDEN[0]) == GOLDEN[1]


def test_normalization_ignores_whitespace_and_case():
    assert normalize_sequence(" mkta\nYIAK\tqr ") == GOLDEN[0]
    assert sequence_hash("mkta yiak\nqr") == GOLDEN[1]


def test_is_seq_hash():
    assert is_seq_hash(GOLDEN[1])
    assert not is_seq_hash(GOLDEN[1].upper())
    assert not is_seq_hash("abc")


def test_read_fasta(tmp_path):
    path = tmp_path / "x.fa"
    path.write_text(">one desc\nMKTA\nyiak\n\n>two\nACGU\n")
    assert list(read_fasta(path)) == [("one desc", "MKTAYIAK"), ("two", "ACGU")]
    path.write_text("mkta\nyiak\n")
    assert list(read_fasta(path)) == [("", "MKTAYIAK")]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def test_normalize_url():
    assert normalize_url("library.test/openapi.json") == BASE
    assert normalize_url("https://library.test/") == BASE
    assert normalize_url("http://x:8000") == "http://x:8000"


def test_no_library_configured_is_a_clear_error():
    with pytest.raises(ConfigError) as info:
        resolve_settings(GlobalOptions())
    assert "msalib configure" in info.value.hint


def test_config_round_trip_and_private_credentials():
    config = Config(default="a", libraries={"a": Library("a", BASE, insecure=True)})
    config.save()
    loaded = Config.load()
    assert loaded.default == "a" and loaded.libraries["a"].insecure is True
    credentials = Credentials()
    credentials.set("a", "api_key", 'k"ey\\1')
    credentials.save()
    assert Credentials.load().get("a", "api_key") == 'k"ey\\1'
    assert Credentials.path().stat().st_mode & 0o777 == 0o600


def test_precedence_flag_env_stored(monkeypatch, tmp_path):
    Config(default="a", libraries={"a": Library("a", BASE)}).save()
    credentials = Credentials()
    credentials.set("a", "api_key", "stored")
    credentials.set("a", "token", "stored-token")
    credentials.save()
    assert resolve_settings(GlobalOptions()).api_key == "stored"
    monkeypatch.setenv("MSALIB_API_KEY", "from-env")
    assert resolve_settings(GlobalOptions()).api_key == "from-env"
    assert resolve_settings(GlobalOptions(api_key="flag")).api_key == "flag"

    assert resolve_settings(GlobalOptions()).token_source == "stored login"
    token_file = tmp_path / "t"
    token_file.write_text("file-token\n")
    settings = resolve_settings(GlobalOptions(token_file=token_file))
    assert (settings.token, settings.token_source) == ("file-token", "--token-file")


def test_url_override_reuses_a_saved_library_or_is_ad_hoc():
    Config(default="a", libraries={"a": Library("a", BASE, insecure=True)}).save()
    saved = resolve_settings(GlobalOptions(url=BASE + "/"))
    assert saved.name == "a" and saved.verify is False
    other = resolve_settings(GlobalOptions(url="https://other.test"))
    assert other.name is None and other.verify is True


def test_condor_token_needs_an_explicit_service(monkeypatch, tmp_path):
    (tmp_path / "msalib.use").write_text("job-token\n")
    (tmp_path / "other.use").write_text("someone-elses\n")
    monkeypatch.setenv("_CONDOR_CREDS", str(tmp_path))
    Config(default="a", libraries={"a": Library("a", BASE)}).save()
    assert resolve_settings(GlobalOptions()).token is None
    Config(default="a", libraries={"a": Library("a", BASE, condor_service="msalib")}).save()
    settings = resolve_settings(GlobalOptions())
    assert (settings.token, settings.token_source) == ("job-token", "$_CONDOR_CREDS")


# ---------------------------------------------------------------------------
# the API description
# ---------------------------------------------------------------------------


def test_auth_schemes_come_from_the_description(old_spec, new_spec):
    assert old_spec.bearer_scheme is None
    assert old_spec.api_key_header == "X-API-Key"
    assert new_spec.bearer_scheme == "HTTPBearer"
    assert new_spec.api_key_header == "X-API-Key"


def test_operations_differ_between_generations(old_spec, new_spec):
    assert old_spec.has("POST", "/v2/query") and new_spec.has("POST", "/v2/query")
    assert not old_spec.has("GET", "/v1/entries") and new_spec.has("GET", "/v1/entries")
    with pytest.raises(NotSupported):
        old_spec.require("GET", "/v1/user")


def test_body_is_shaped_to_the_contract(old_spec, new_spec):
    values = {"sequence": "MK", "molecule_type": None, "artifact_types": None, "sources": None}
    assert old_spec.prepare_body("POST", "/v1/query", values) == {"sequence": "MK"}
    # A field the older API lacks is dropped when defaulted, refused when asked for.
    values["molecule_type"] = "rna"
    assert old_spec.prepare_body("POST", "/v1/query", values) == {"sequence": "MK"}
    with pytest.raises(NotSupported):
        old_spec.prepare_body("POST", "/v1/query", values, {"molecule_type"})
    assert new_spec.prepare_body("POST", "/v1/query", values)["molecule_type"] == "rna"


def test_enums_and_required_fields_are_checked(new_spec):
    with pytest.raises(UsageError, match="not valid for --molecule-type. Use protein, rna or dna"):
        new_spec.prepare_body("POST", "/v1/query", {"sequence": "MK", "molecule_type": "lipid"})
    with pytest.raises(UsageError, match="not valid for --artifact"):
        new_spec.prepare_body("POST", "/v1/query", {"sequence": "MK", "artifact_types": ["pdb"]})
    with pytest.raises(UsageError, match="db_version"):
        new_spec.prepare_body("POST", "/v1/uploads/request", {"sequence": "MK"})


def test_optional_body_schema_is_resolved(new_spec):
    path = "/v1/uploads/{ingestion_id}/complete"
    assert new_spec.body_fields("POST", path) == {"requester"}


def test_query_params_are_filtered(old_spec, new_spec):
    path = "/v1/admin/classification/pending.fa"
    values = {"limit": 5, "molecule_type": "rna", "min_length": None}
    assert old_spec.filter_params("GET", path, values) == {"limit": 5}
    assert new_spec.filter_params("GET", path, values) == {"limit": 5, "molecule_type": "rna"}
    with pytest.raises(NotSupported):
        old_spec.filter_params("GET", path, values, {"molecule_type"})


# ---------------------------------------------------------------------------
# the HTTP client
# ---------------------------------------------------------------------------


def make_client(mock_api, generation="new", **settings) -> Client:
    mock_api.get("/openapi.json").mock(
        return_value=httpx.Response(200, json=load_spec_doc(generation))
    )
    client = Client(Settings(name="lib", url=BASE, **settings))
    client._sleep = lambda seconds: None
    return client


def sent_headers(route) -> httpx.Headers:
    return route.calls.last.request.headers


def test_bearer_token_preferred_where_accepted(mock_api):
    route = mock_api.get("/v1/stats").mock(return_value=httpx.Response(200, json={"data": {}}))
    make_client(mock_api, token="tok", api_key="key").call("GET", "/v1/stats")
    assert sent_headers(route)["authorization"] == "Bearer tok"
    assert "x-api-key" not in sent_headers(route)


def test_token_never_sent_to_a_key_only_library(mock_api):
    route = mock_api.get("/v1/stats").mock(return_value=httpx.Response(200, json={"data": {}}))
    make_client(mock_api, "old", token="tok", api_key="key").call("GET", "/v1/stats")
    assert "authorization" not in sent_headers(route)
    assert sent_headers(route)["x-api-key"] == "key"


def test_admin_key_used_only_for_admin_operations(mock_api):
    admin = mock_api.get("/v1/admin/config").mock(return_value=httpx.Response(200, json={}))
    stats = mock_api.get("/v1/stats").mock(return_value=httpx.Response(200, json={}))
    client = make_client(mock_api, api_key="user-key", admin_key="admin-key")
    client.call("GET", "/v1/admin/config")
    client.call("GET", "/v1/stats")
    assert sent_headers(admin)["x-api-key"] == "admin-key"
    assert sent_headers(stats)["x-api-key"] == "user-key"


def test_no_credential_means_no_auth_header(mock_api):
    route = mock_api.get("/healthz").mock(return_value=httpx.Response(200, json={"status": "ok"}))
    assert make_client(mock_api).call("GET", "/healthz") == {"status": "ok"}
    assert "authorization" not in sent_headers(route) and "x-api-key" not in sent_headers(route)


def test_unsupported_operation_is_refused_before_any_request(mock_api):
    route = mock_api.get("/v1/entries").mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(NotSupported):
        make_client(mock_api, "old").call("GET", "/v1/entries")
    assert not route.called


def test_path_parameters_are_escaped(mock_api):
    route = mock_api.put(path__regex=r"/v1/admin/sources/.*").mock(
        return_value=httpx.Response(200, json={})
    )
    make_client(mock_api).call(
        "PUT", "/v1/admin/sources/{name}", path_params={"name": "A B/C"}, json={"enabled": True}
    )
    assert route.calls.last.request.url.raw_path == b"/v1/admin/sources/A%20B%2FC"


def test_error_envelope_is_parsed():
    response = httpx.Response(
        409,
        json={"error": {"code": "already_cached", "message": "exists", "osdf_uri": "osdf:///x"}},
    )
    error = api_error_from(response)
    assert (error.status, error.code, error.message) == (409, "already_cached", "exists")
    assert error.extra == {"osdf_uri": "osdf:///x"}


def test_validation_errors_are_readable():
    detail = [{"loc": ["body", "db_version"], "msg": "Field required", "type": "missing"}]
    error = api_error_from(httpx.Response(422, json={"detail": detail}))
    assert error.code == "validation_error" and error.message == "db_version: Field required"


def test_remedy_and_enrollment_become_hints():
    remedy = api_error_from(
        httpx.Response(401, json={"error": {"code": "x", "message": "m", "remedy": "do this"}})
    )
    assert remedy.hint == "do this"
    enrol = api_error_from(
        httpx.Response(
            403,
            json={
                "error": {
                    "code": "x",
                    "message": "m",
                    "enrollment": {"url": "https://e", "message": "Enrol:"},
                }
            },
        )
    )
    assert enrol.hint == "Enrol: https://e"


def test_transient_failures_are_retried(mock_api):
    route = mock_api.get("/v1/stats").mock(
        side_effect=[httpx.Response(503), httpx.ConnectError("down"), httpx.Response(200, json={})]
    )
    assert make_client(mock_api).call("GET", "/v1/stats") == {}
    assert route.call_count == 3


def test_client_errors_are_not_retried(mock_api):
    route = mock_api.get("/v1/stats").mock(
        return_value=httpx.Response(400, json={"error": {"code": "bad", "message": "no"}})
    )
    with pytest.raises(ApiError):
        make_client(mock_api).call("GET", "/v1/stats")
    assert route.call_count == 1


def test_unreachable_library(mock_api):
    mock_api.get("/openapi.json").mock(side_effect=httpx.ConnectError("refused"))
    client = Client(Settings(name="lib", url=BASE))
    client._sleep = lambda seconds: None
    with pytest.raises(TransportError):
        client.call("GET", "/healthz")


def test_certificate_failure_explains_the_choices(mock_api):
    mock_api.get("/openapi.json").mock(
        side_effect=httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] unable to get issuer")
    )
    with pytest.raises(TLSError) as info:
        Client(Settings(name="lib", url=BASE)).call("GET", "/healthz")
    assert "--ca-bundle" in info.value.hint and "--insecure" in info.value.hint


def test_description_is_cached_between_clients(mock_api):
    spec_route = mock_api.get("/openapi.json").mock(
        return_value=httpx.Response(200, json=load_spec_doc("new"))
    )
    mock_api.get("/healthz").mock(return_value=httpx.Response(200, json={}))
    for _ in range(2):
        Client(Settings(name="lib", url=BASE)).call("GET", "/healthz")
    assert spec_route.call_count == 1
    Client(Settings(name="lib", url=BASE), refresh_spec=True).call("GET", "/healthz")
    assert spec_route.call_count == 2


def test_device_sign_in_stream_is_followed(mock_api, capsys):
    prompt = "To continue, open this link:\n\n  https://idp/device?code=ABC\n\nWaiting ...\n\n"
    mock_api.post("/v1/query").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8", "cache-control": "no-store"},
            content=(prompt + '{"results": []}\n').encode(),
        )
    )
    mock_api.get("/openapi.json").mock(return_value=httpx.Response(200, json=load_spec_doc("new")))
    client = Client(Settings(name="lib", url=BASE), device_login=True)
    assert client.call("POST", "/v1/query", json={"sequence": "MK"}) == {"results": []}
    shown = capsys.readouterr().err
    assert "https://idp/device?code=ABC" in shown and "results" not in shown


def test_refused_device_sign_in_is_an_error(mock_api):
    text = "To continue ...\n\nSign-in was not completed. The request was rejected.\n"
    mock_api.post("/v1/query").mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/plain", "cache-control": "no-store"}, content=text
        )
    )
    mock_api.get("/openapi.json").mock(return_value=httpx.Response(200, json=load_spec_doc("new")))
    client = Client(Settings(name="lib", url=BASE), device_login=True)
    with pytest.raises(ApiError) as info:
        client.call("POST", "/v1/query", json={"sequence": "MK"})
    assert info.value.code == "login_not_completed" and "rejected" in info.value.message
