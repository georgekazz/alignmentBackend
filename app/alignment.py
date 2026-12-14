"""Matcher construction and caching shared by the alignment endpoints."""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from typing import Dict, Optional, Tuple

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.config import log, settings
from app.matcher import DEFAULT_WEIGHTS, MatchConfig, Matcher, MatchTooLarge
from app.models import File, LinkType, Project
from app.rdf_utils import load_parsed_graph, triples_path_for

METHODS = ("lexical", "semantic", "hybrid")

_embedding_model = None
_model_lock = threading.Lock()


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as e:  # pragma: no cover
                    raise HTTPException(status_code=503, detail=f"Semantic matching is not available: {e}")
                log.info("Loading embedding model %s", settings.embedding_model)
                try:
                    _embedding_model = SentenceTransformer(settings.embedding_model)
                except Exception as e:  # noqa: BLE001 - download / disk errors
                    raise HTTPException(status_code=503, detail=f"Could not load the language model: {e}. Use lexical matching.")
    return _embedding_model


def parse_weights(weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    w = dict(DEFAULT_WEIGHTS)
    if not weights:
        return w
    bad = set(weights) - set(w)
    if bad:
        raise HTTPException(status_code=400, detail=f"Unknown signals: {sorted(bad)}. Known: {sorted(w)}")
    for k, v in weights.items():
        if v is None or float(v) < 0:
            raise HTTPException(status_code=400, detail=f"Weight of {k} must be a number >= 0")
        w[k] = float(v)
    return w


def weights_from_query(weights: Optional[str]) -> Optional[Dict[str, float]]:
    if not weights:
        return None
    try:
        parsed = json.loads(weights)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="weights must be a JSON object")
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="weights must be a JSON object")
    return parsed


def build_config(method: str, use_context: bool = False, structural_threshold: float = 0.6,
                 propagation_iterations: int = 2, candidate_floor: float = 0.35,
                 weights: Optional[Dict[str, float]] = None) -> MatchConfig:
    if method not in METHODS:
        raise HTTPException(status_code=400, detail=f"method must be one of {', '.join(METHODS)}")
    return MatchConfig(
        method=method,
        weights=parse_weights(weights),
        candidate_floor=candidate_floor,
        structural_threshold=structural_threshold,
        propagation_iterations=propagation_iterations,
        use_context=use_context,
        preferred_lang=settings.preferred_lang,
    )


def project_files(db: Session, project: Project) -> Tuple[File, File]:
    file1 = db.get(File, project.file1_id)
    file2 = db.get(File, project.file2_id)
    if not file1 or not file2:
        raise HTTPException(status_code=404, detail="The files of this project no longer exist")
    return file1, file2


_matchers: "OrderedDict[tuple, Matcher]" = OrderedDict()
_matchers_lock = threading.Lock()
_build_locks: Dict[tuple, threading.Lock] = {}


def get_matcher(db: Session, project: Project, cfg: MatchConfig, reverse: bool = False) -> Matcher:
    """The matcher for a project and configuration, computed once and kept in an LRU cache.
    Concurrent requests for the same key wait for the first one instead of recomputing."""
    file1, file2 = project_files(db, project)
    g1, g2 = load_parsed_graph(file1, db), load_parsed_graph(file2, db)
    key = (
        file1.id, file2.id,
        os.path.getmtime(triples_path_for(file1)), os.path.getmtime(triples_path_for(file2)),
        cfg.method, cfg.use_context, cfg.structural_threshold, cfg.propagation_iterations, cfg.candidate_floor,
        tuple(sorted(cfg.weights.items())),
    )
    with _matchers_lock:
        m = _matchers.get(key)
        if m is not None:
            _matchers.move_to_end(key)
        else:
            build_lock = _build_locks.setdefault(key, threading.Lock())
    if m is None:
        with build_lock:
            with _matchers_lock:
                m = _matchers.get(key)
            if m is None:
                model = get_embedding_model() if cfg.method in ("semantic", "hybrid") else None
                try:
                    m = Matcher(g1, g2, cfg, model)
                except MatchTooLarge as e:
                    raise HTTPException(status_code=422, detail=str(e))
                finally:
                    with _matchers_lock:
                        _build_locks.pop(key, None)
                with _matchers_lock:
                    _matchers[key] = m
                    while len(_matchers) > settings.matcher_cache_size:
                        _matchers.popitem(last=False)
    return m.transposed() if reverse else m


def clear_matcher_cache() -> None:
    with _matchers_lock:
        _matchers.clear()


# --------------------------------------------------------------------------- link types
def link_type_uri(lt: LinkType) -> Optional[str]:
    """The predicate URI of a link type, whichever of the two columns holds it."""
    for v in (lt.inner, lt.value):
        if v and v.startswith("http"):
            return v
    return None


def link_type_name(lt: LinkType) -> str:
    for v in (lt.value, lt.inner):
        if v and not v.startswith("http"):
            return v
    uri = link_type_uri(lt) or ""
    return uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1] or f"type {lt.id}"


def mapping_link_types(db: Session) -> Dict[str, int]:
    """SKOS mapping relation name -> link type id."""
    from rdflib.namespace import SKOS

    out: Dict[str, int] = {}
    for lt in db.query(LinkType).order_by(LinkType.id).all():
        uri = link_type_uri(lt) or ""
        if uri.startswith(str(SKOS)):
            out.setdefault(uri[len(str(SKOS)):], lt.id)
    return out
