"""
RAG (Retrieval-Augmented Generation) Tools for AI Co-Scientist
Uses LangChain for document retrieval and vectorization

This module provides real literature search and retrieval capabilities
for Generation Agent and Reflection Agent.
"""

from typing import List, Dict, Optional, Any
import os
import re
import requests
import xml.etree.ElementTree as ET
from datetime import datetime

LANGCHAIN_AVAILABLE = False
LANGCHAIN_IMPORT_ERROR = None
LANGCHAIN_WARNED = False
LANGCHAIN_RUNTIME_WARNED = False
RecursiveCharacterTextSplitter = None
FAISS = None
HuggingFaceEmbeddings = None
Document = None
PUBMED_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "for", "with", "without", "to",
    "in", "on", "by", "from", "is", "are", "was", "were", "be", "been",
    "can", "could", "may", "might", "this", "that", "these", "those",
    "using", "used", "into", "via", "across", "between", "within",
    "approach", "strategy", "treatment", "therapeutic", "hypothesis",
}
BIOMEDICAL_HINTS = {
    "disease", "patient", "patients", "clinical", "trial", "therapy", "therapeutic",
    "drug", "drugs", "biomarker", "cancer", "tumor", "leukemia", "oncology",
    "genome", "genetic", "protein", "enzyme", "pathway", "cell", "cells",
    "immune", "immunotherapy", "diagnosis", "diagnostic", "safety", "toxicity",
    "dose", "pharmacology", "pubmed", "pmid", "epidemiology", "biomedical",
}


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _load_langchain_components() -> bool:
    """
    Lazily import LangChain components.
    This avoids hard failures at module import time (e.g. TF/Keras conflicts).
    """
    global LANGCHAIN_AVAILABLE
    global LANGCHAIN_IMPORT_ERROR
    global RecursiveCharacterTextSplitter
    global FAISS
    global HuggingFaceEmbeddings
    global Document

    if LANGCHAIN_AVAILABLE:
        return True

    # Force transformers to avoid TensorFlow/Keras path for sentence-transformers usage.
    os.environ.setdefault("USE_TF", "0")
    # Work around protobuf C-extension compatibility issues seen in some stacks.
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

    first_error = None
    try:
        # LangChain 1.x split packages
        from langchain_text_splitters.character import RecursiveCharacterTextSplitter as _RCTS
        from langchain_community.vectorstores import FAISS as _FAISS
        from langchain_core.documents import Document as _Document
        try:
            from langchain_huggingface import HuggingFaceEmbeddings as _HFE
        except Exception:
            from langchain_community.embeddings import HuggingFaceEmbeddings as _HFE

        RecursiveCharacterTextSplitter = _RCTS
        FAISS = _FAISS
        HuggingFaceEmbeddings = _HFE
        Document = _Document
        LANGCHAIN_AVAILABLE = True
        LANGCHAIN_IMPORT_ERROR = None
        return True
    except Exception as e:
        first_error = e
        try:
            # Backward compatibility for older monolithic versions
            from langchain.text_splitter import RecursiveCharacterTextSplitter as _RCTS
            from langchain.vectorstores import FAISS as _FAISS
            from langchain.embeddings import HuggingFaceEmbeddings as _HFE
            from langchain.docstore.document import Document as _Document

            RecursiveCharacterTextSplitter = _RCTS
            FAISS = _FAISS
            HuggingFaceEmbeddings = _HFE
            Document = _Document
            LANGCHAIN_AVAILABLE = True
            LANGCHAIN_IMPORT_ERROR = None
            return True
        except Exception as e2:
            # Keep the primary (new-path) failure if old imports are simply missing.
            if isinstance(e2, ModuleNotFoundError) and first_error is not None:
                LANGCHAIN_IMPORT_ERROR = first_error
            else:
                LANGCHAIN_IMPORT_ERROR = e2
            LANGCHAIN_AVAILABLE = False
            return False


class RAGTools:
    """
    RAG tools for literature retrieval and document processing
    
    Integrates:
    - PubMed for biomedical literature
    - ArXiv for preprints (optional)
    - LangChain for vectorization and retrieval
    """
    
    def __init__(self,
                 use_real_api: bool = True,
                 enable_vectorization: Optional[bool] = None):
        """
        Initialize RAG tools
        
        Args:
            use_real_api: If True, use real APIs; if False, simulate
        """
        self.use_real_api = use_real_api
        # Default to full mode in the dedicated environment.
        if enable_vectorization is None:
            env_val = os.getenv("RAG_ENABLE_LOCAL_EMBEDDINGS", "1").strip().lower()
            enable_vectorization = env_val in {"1", "true", "yes", "on"}
        self.enable_vectorization = bool(enable_vectorization)
        self.vector_store = None
        self.embeddings = None
        self.text_splitter = None
        self.enabled_sources = self._parse_enabled_sources()
        self.source_policy = self._default_source_policy()
        self.metrics = {
            "search_calls": 0,
            "query_rewrites": 0,
            "source_hits": {src: 0 for src in self.enabled_sources},
            "total_papers_returned": 0,
        }
        self.set_source_policy(self.source_policy, update_env=False)

        if not self.enable_vectorization:
            print(
                "[RAG] Vectorization disabled (stable mode); retrieval uses source search only "
                f"({', '.join(self.enabled_sources)})"
            )
            return

        langchain_ready = _load_langchain_components()

        if langchain_ready and use_real_api:
            try:
                # Initialize embeddings (local, no API key needed)
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                # Text splitter for chunking
                self.text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                print("[RAG] Initialized with LangChain")
            except Exception as e:
                # Fallback to simulated RAG if optional ML stack is broken.
                self.use_real_api = False
                global LANGCHAIN_RUNTIME_WARNED
                if not LANGCHAIN_RUNTIME_WARNED:
                    print(
                        "Warning: LangChain runtime init failed; using simulated RAG. "
                        f"Reason: {type(e).__name__}: {e}"
                    )
                    LANGCHAIN_RUNTIME_WARNED = True
                print("[RAG] Using simulated mode")
        else:
            global LANGCHAIN_WARNED
            if use_real_api and LANGCHAIN_IMPORT_ERROR is not None and not LANGCHAIN_WARNED:
                print(
                    "Warning: LangChain import failed; using simulated RAG. "
                    f"Reason: {type(LANGCHAIN_IMPORT_ERROR).__name__}: {LANGCHAIN_IMPORT_ERROR}"
                )
                LANGCHAIN_WARNED = True
            print("[RAG] Using simulated mode")

    def _parse_enabled_sources(self) -> List[str]:
        """Parse retrieval sources from env (defaults to arxiv + pubmed)."""
        raw = os.getenv("RAG_SOURCES", "arxiv,pubmed").strip().lower()
        if not raw:
            return ["arxiv", "pubmed"]
        parsed = []
        for token in raw.split(","):
            tok = token.strip()
            if tok in {"pubmed", "arxiv"} and tok not in parsed:
                parsed.append(tok)
        return parsed or ["arxiv", "pubmed"]

    def _default_source_policy(self) -> Dict[str, Any]:
        """Build default source-governance policy from environment."""
        min_year_raw = os.getenv("RAG_MIN_YEAR", "").strip()
        try:
            min_year = int(min_year_raw) if min_year_raw else None
        except ValueError:
            min_year = None
        allowed = self._parse_enabled_sources()
        return {
            "allowed_sources": allowed,
            "source_priorities": {"pubmed": 1.0, "arxiv": 0.85},
            "max_results_per_source": {},
            "require_persistent_id": _is_truthy(os.getenv("RAG_REQUIRE_PERSISTENT_ID", "0")),
            "min_year": min_year,
            "auto_routing": _is_truthy(os.getenv("RAG_AUTO_SOURCE_ROUTING", "1")),
            "strict_mode": False,
        }

    def get_source_policy_snapshot(self) -> Dict[str, Any]:
        """Return a copy-safe view of current source policy."""
        return {
            "allowed_sources": list(self.source_policy.get("allowed_sources", [])),
            "source_priorities": dict(self.source_policy.get("source_priorities", {})),
            "max_results_per_source": dict(self.source_policy.get("max_results_per_source", {})),
            "require_persistent_id": bool(self.source_policy.get("require_persistent_id", False)),
            "min_year": self.source_policy.get("min_year"),
            "auto_routing": bool(self.source_policy.get("auto_routing", True)),
            "strict_mode": bool(self.source_policy.get("strict_mode", False)),
        }

    def set_source_policy(self,
                          policy: Optional[Dict[str, Any]],
                          update_env: bool = True) -> Dict[str, Any]:
        """
        Update trusted-source policy at runtime.
        Policy keys:
        - allowed_sources: ["pubmed", "arxiv"]
        - source_priorities: {"pubmed": 1.0, "arxiv": 0.8}
        - max_results_per_source: {"pubmed": 6, "arxiv": 6}
        - require_persistent_id: bool
        - min_year: int | None
        - auto_routing: bool
        - strict_mode: bool
        """
        incoming = policy if isinstance(policy, dict) else {}
        merged = self._default_source_policy()
        merged.update({k: v for k, v in incoming.items() if v is not None})

        allowed = []
        for src in merged.get("allowed_sources", []):
            name = str(src).strip().lower()
            if name in {"pubmed", "arxiv"} and name not in allowed:
                allowed.append(name)
        if not allowed:
            allowed = ["arxiv", "pubmed"]
        merged["allowed_sources"] = allowed

        priorities = {}
        for src, value in (merged.get("source_priorities") or {}).items():
            name = str(src).strip().lower()
            if name not in allowed:
                continue
            try:
                priorities[name] = float(value)
            except (TypeError, ValueError):
                continue
        for src in allowed:
            priorities.setdefault(src, 1.0)
        merged["source_priorities"] = priorities

        caps = {}
        for src, value in (merged.get("max_results_per_source") or {}).items():
            name = str(src).strip().lower()
            if name not in allowed:
                continue
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                continue
            if ivalue > 0:
                caps[name] = ivalue
        merged["max_results_per_source"] = caps

        min_year = merged.get("min_year")
        try:
            merged["min_year"] = int(min_year) if min_year is not None else None
        except (TypeError, ValueError):
            merged["min_year"] = None

        merged["require_persistent_id"] = _is_truthy(merged.get("require_persistent_id"))
        merged["auto_routing"] = _is_truthy(merged.get("auto_routing"))
        merged["strict_mode"] = _is_truthy(merged.get("strict_mode"))

        self.source_policy = merged
        self.enabled_sources = list(self.source_policy["allowed_sources"])
        for src in self.enabled_sources:
            self.metrics["source_hits"].setdefault(src, 0)

        if update_env:
            os.environ["RAG_SOURCES"] = ",".join(self.enabled_sources)
            os.environ["RAG_AUTO_SOURCE_ROUTING"] = "1" if self.source_policy["auto_routing"] else "0"
            os.environ["RAG_REQUIRE_PERSISTENT_ID"] = (
                "1" if self.source_policy["require_persistent_id"] else "0"
            )
            if self.source_policy["min_year"] is not None:
                os.environ["RAG_MIN_YEAR"] = str(self.source_policy["min_year"])
            elif "RAG_MIN_YEAR" in os.environ:
                os.environ.pop("RAG_MIN_YEAR")
        return self.get_source_policy_snapshot()

    def _is_biomedical_query(self, query: str) -> bool:
        """Heuristic routing signal: whether query looks biomedical/clinical."""
        text = (query or "").lower()
        if not text:
            return False
        tokens = re.findall(r"[A-Za-z0-9\-\+]{3,}", text)
        token_set = set(tokens)
        return len(token_set.intersection(BIOMEDICAL_HINTS)) >= 2

    def _extract_query_keywords(self, text: str, max_terms: int = 10) -> List[str]:
        """Extract compact deduplicated keywords from free text query."""
        tokens = re.findall(r"[A-Za-z0-9\-\+]{3,}", (text or "").lower())
        keywords = []
        for tok in tokens:
            if tok in PUBMED_STOPWORDS:
                continue
            if tok not in keywords:
                keywords.append(tok)
        return keywords[:max(1, max_terms)]

    def _build_generic_query_candidates(self, query: str) -> List[str]:
        """
        Build progressively broader candidates.
        Pattern: exact -> grouped boolean -> short keyword fallback.
        """
        raw = (query or "").strip()
        if not raw:
            return []
        keywords = self._extract_query_keywords(raw, max_terms=10)
        candidates = [raw]
        if keywords:
            # Keep one query with looser recall than strict all-AND.
            if len(keywords) >= 3:
                grouped = f"({keywords[0]} OR {keywords[1]}) AND " + " AND ".join(keywords[2:7])
                candidates.append(grouped)
            candidates.append(" ".join(keywords[:6]))
        deduped = []
        for c in candidates:
            norm = c.strip()
            if norm and norm not in deduped:
                deduped.append(norm)
        return deduped[:3]

    def _build_arxiv_query_candidates(self, query: str) -> List[str]:
        """Build arXiv query candidates with increasing recall."""
        raw = (query or "").strip()
        if not raw:
            return []
        keywords = self._extract_query_keywords(raw, max_terms=8)
        candidates = [f"all:{raw}"]
        if keywords:
            ti_abs_terms = " AND ".join([f"(ti:{k} OR abs:{k})" for k in keywords[:6]])
            candidates.append(ti_abs_terms)
            candidates.append(f"all:{' '.join(keywords[:6])}")
        deduped = []
        for c in candidates:
            norm = c.strip()
            if norm and norm not in deduped:
                deduped.append(norm)
        return deduped[:3]

    def _select_sources_for_query(self, query: str) -> List[str]:
        """
        Select active sources for this query.
        By default routes non-biomedical queries to arXiv when available.
        """
        active = list(self.source_policy.get("allowed_sources", self.enabled_sources))
        auto_route = bool(self.source_policy.get("auto_routing", True))
        if not auto_route or len(active) <= 1:
            return active

        if self._is_biomedical_query(query):
            return active

        # Non-biomedical: avoid PubMed-first bias if arXiv is available.
        if "arxiv" in active and not self.source_policy.get("strict_mode", False):
            return ["arxiv"]
        return active
    
    def search_pubmed(self, 
                     query: str, 
                     max_results: int = 10) -> List[Dict[str, str]]:
        """
        Search PubMed for scientific literature
        
        Args:
            query: Search query
            max_results: Maximum number of results
            
        Returns:
            List of paper dicts with title, abstract, authors, etc.
        """
        if not self.use_real_api:
            return self._simulated_search(query, max_results)

        query_candidates = self._build_pubmed_query_candidates(query)
        if not query_candidates:
            query_candidates = [query]

        try:
            for i, term in enumerate(query_candidates):
                search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                search_params = {
                    'db': 'pubmed',
                    'term': term,
                    'retmax': max_results,
                    'retmode': 'json',
                    'sort': 'relevance'
                }

                suffix = f" [fallback {i + 1}/{len(query_candidates)}]" if i > 0 else ""
                print(f"  [PubMed] Searching for: {term[:50]}...{suffix}")
                search_response = requests.get(search_url, params=search_params, timeout=30)
                search_response.raise_for_status()
                search_data = search_response.json()

                pmids = search_data.get('esearchresult', {}).get('idlist', [])
                if not pmids:
                    continue

                print(f"  [PubMed] Found {len(pmids)} papers")

                fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                fetch_params = {
                    'db': 'pubmed',
                    'id': ','.join(pmids),
                    'retmode': 'xml'
                }

                fetch_response = requests.get(fetch_url, params=fetch_params, timeout=30)
                fetch_response.raise_for_status()

                root = ET.fromstring(fetch_response.content)
                papers = []

                for article in root.findall('.//PubmedArticle'):
                    try:
                        title_elem = article.find('.//ArticleTitle')
                        title = title_elem.text if title_elem is not None else "No title"

                        abstract_elem = article.find('.//AbstractText')
                        abstract = abstract_elem.text if abstract_elem is not None else "No abstract available"

                        author_elems = article.findall('.//Author')
                        authors = []
                        for author in author_elems[:3]:
                            lastname = author.find('.//LastName')
                            forename = author.find('.//ForeName')
                            if lastname is not None:
                                name = lastname.text
                                if forename is not None:
                                    name = f"{forename.text} {name}"
                                authors.append(name)

                        year_elem = article.find('.//PubDate/Year')
                        year = year_elem.text if year_elem is not None else "Unknown"

                        pmid_elem = article.find('.//PMID')
                        pmid = pmid_elem.text if pmid_elem is not None else ""

                        papers.append({
                            'title': title,
                            'abstract': abstract,
                            'authors': authors,
                            'year': year,
                            'pmid': pmid,
                            'evidence_id': pmid,
                            'source': 'PubMed',
                            'url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
                        })

                    except Exception as e:
                        print(f"  [PubMed] Error parsing article: {e}")
                        continue

                print(f"  [PubMed] Retrieved {len(papers)} papers successfully")
                return papers

            print(f"  [PubMed] No results found")
            return []
        except Exception as e:
            print(f"  [PubMed] Error: {str(e)[:100]}")
            return []

    def _build_pubmed_query_candidates(self, query: str) -> List[str]:
        """Generate progressively simplified PubMed query candidates."""
        raw = (query or "").strip()
        if not raw:
            return []

        candidates = self._build_generic_query_candidates(raw)
        keywords = self._extract_query_keywords(raw, max_terms=8)
        if keywords and self._is_biomedical_query(raw):
            tiab = " AND ".join([f"\"{k}\"[Title/Abstract]" for k in keywords[:6]])
            candidates.append(tiab)

        deduped = []
        for c in candidates:
            norm = c.strip()
            if norm and norm not in deduped:
                deduped.append(norm)
        return deduped[:3]

    def search_arxiv(self, query: str, max_results: int = 10) -> List[Dict[str, str]]:
        """Search arXiv API for preprints."""
        if not self.use_real_api:
            return []

        try:
            url = "https://export.arxiv.org/api/query"
            query_candidates = self._build_arxiv_query_candidates(query) or [f"all:{query}"]
            for i, term in enumerate(query_candidates):
                params = {
                    "search_query": term,
                    "start": 0,
                    "max_results": max_results,
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                }
                suffix = f" [fallback {i + 1}/{len(query_candidates)}]" if i > 0 else ""
                print(f"  [arXiv] Searching for: {term[:50]}...{suffix}")
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()

                root = ET.fromstring(response.text)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                papers = []
                for entry in root.findall("atom:entry", ns):
                    title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
                    summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
                    id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                    published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
                    year = published[:4] if len(published) >= 4 else "Unknown"
                    authors = []
                    for author in entry.findall("atom:author", ns)[:3]:
                        name = (author.findtext("atom:name", default="", namespaces=ns) or "").strip()
                        if name:
                            authors.append(name)
                    arxiv_id = id_url.rsplit("/", 1)[-1] if id_url else ""
                    if not title:
                        continue
                    evidence_id = arxiv_id or id_url or ""
                    papers.append({
                        "title": title,
                        "abstract": summary or "No abstract available",
                        "authors": authors,
                        "year": year,
                        "pmid": "",
                        "arxiv_id": arxiv_id,
                        "evidence_id": evidence_id,
                        "source": "arXiv",
                        "url": id_url,
                    })
                if papers:
                    print(f"  [arXiv] Retrieved {len(papers)} papers successfully")
                    return papers
            print("  [arXiv] Retrieved 0 papers successfully")
            return []
        except Exception as e:
            print(f"  [arXiv] Error: {str(e)[:100]}")
            return []

    def _paper_evidence_id(self, paper: Dict[str, Any]) -> str:
        """Extract persistent source identifier for governance checks."""
        return (
            str(paper.get("evidence_id") or "").strip()
            or str(paper.get("pmid") or "").strip()
            or str(paper.get("arxiv_id") or "").strip()
            or str(paper.get("url") or "").strip()
        )

    def _paper_year_value(self, paper: Dict[str, Any]) -> int:
        """Parse paper year for ranking/filtering."""
        try:
            return int(str(paper.get("year", "")).strip()[:4])
        except Exception:
            return 0

    def _source_priority(self, source_name: str) -> float:
        """Get source priority weight from policy."""
        source = str(source_name or "").strip().lower()
        return float(self.source_policy.get("source_priorities", {}).get(source, 1.0))

    def _apply_source_policy_filters(self,
                                     papers: List[Dict[str, Any]],
                                     max_results: int) -> List[Dict[str, Any]]:
        """Apply trusted-source governance filters and ranking."""
        if not papers:
            return []
        allowed = set(self.source_policy.get("allowed_sources", self.enabled_sources))
        min_year = self.source_policy.get("min_year")
        require_id = bool(self.source_policy.get("require_persistent_id", False))
        strict_mode = bool(self.source_policy.get("strict_mode", False))

        filtered = []
        per_source_counts: Dict[str, int] = {}
        per_source_cap = self.source_policy.get("max_results_per_source", {}) or {}

        ranked = sorted(
            papers,
            key=lambda p: (
                self._source_priority(str(p.get("source", "")).strip().lower()),
                self._paper_year_value(p),
            ),
            reverse=True,
        )

        for paper in ranked:
            source = str(paper.get("source", "")).strip().lower()
            if source and source not in allowed:
                continue
            if min_year is not None and self._paper_year_value(paper) and self._paper_year_value(paper) < int(min_year):
                continue
            if require_id and not self._paper_evidence_id(paper):
                continue

            cap = per_source_cap.get(source)
            if cap is not None and per_source_counts.get(source, 0) >= int(cap):
                continue

            filtered.append(paper)
            per_source_counts[source] = per_source_counts.get(source, 0) + 1
            if len(filtered) >= max_results:
                break

        if strict_mode and not filtered:
            return []
        return filtered[:max_results]

    def _search_multi_source(self, query: str, max_results: int) -> List[Dict[str, str]]:
        """Retrieve papers across enabled sources and de-duplicate."""
        self.metrics["search_calls"] = self.metrics.get("search_calls", 0) + 1
        if not self.use_real_api:
            papers = self._simulated_search(query, max_results)
            papers = self._apply_source_policy_filters(papers, max_results)
            self.metrics["total_papers_returned"] += len(papers)
            return papers

        active_sources = self._select_sources_for_query(query)
        per_source_default = max(2, max_results // max(1, len(active_sources)))
        per_source_caps = self.source_policy.get("max_results_per_source", {}) or {}

        def _source_limit(source: str) -> int:
            cap = per_source_caps.get(source)
            try:
                cap_val = int(cap) if cap is not None else None
            except (TypeError, ValueError):
                cap_val = None
            if cap_val is not None and cap_val > 0:
                return cap_val
            return per_source_default

        combined: List[Dict[str, str]] = []
        seen_titles = set()
        source_hit_count = {src: 0 for src in active_sources}

        if "pubmed" in active_sources:
            query_candidates = self._build_pubmed_query_candidates(query)
            self.metrics["query_rewrites"] += max(0, len(query_candidates) - 1)
            pubmed_results = self.search_pubmed(query, _source_limit("pubmed"))
            for p in pubmed_results:
                key = (p.get("title") or "").strip().lower()
                if not key or key in seen_titles:
                    continue
                seen_titles.add(key)
                combined.append(p)
                source_hit_count["pubmed"] += 1

        if "arxiv" in active_sources:
            arxiv_query_candidates = self._build_arxiv_query_candidates(query)
            self.metrics["query_rewrites"] += max(0, len(arxiv_query_candidates) - 1)
            arxiv_results = self.search_arxiv(query, _source_limit("arxiv"))
            for p in arxiv_results:
                key = (p.get("title") or "").strip().lower()
                if not key or key in seen_titles:
                    continue
                seen_titles.add(key)
                combined.append(p)
                source_hit_count["arxiv"] += 1

        # Recall fallback: if domain routing excluded PubMed and nothing was found,
        # try a lightweight PubMed pass when enabled.
        if not combined and "pubmed" in self.enabled_sources and "pubmed" not in active_sources:
            pubmed_results = self.search_pubmed(query, max(2, _source_limit("pubmed") // 2))
            for p in pubmed_results:
                key = (p.get("title") or "").strip().lower()
                if not key or key in seen_titles:
                    continue
                seen_titles.add(key)
                combined.append(p)
                source_hit_count["pubmed"] = source_hit_count.get("pubmed", 0) + 1

        combined = self._apply_source_policy_filters(combined, max_results=max_results)
        for src, count in source_hit_count.items():
            if count > 0:
                self.metrics["source_hits"][src] = self.metrics["source_hits"].get(src, 0) + count
        self.metrics["total_papers_returned"] += len(combined)
        return combined[:max_results]

    def _compute_evidence_score(self,
                                papers: List[Dict[str, Any]],
                                retrieved: List[Dict[str, Any]]) -> float:
        """Compute a bounded evidence score from volume, recency, diversity, and retrieval quality."""
        if not papers:
            return 0.0

        volume = min(1.0, len(papers) / 8.0)

        current_year = datetime.utcnow().year
        recency_vals = []
        for p in papers[:10]:
            try:
                year = int(str(p.get("year", "")).strip()[:4])
                age = max(0, current_year - year)
                recency_vals.append(max(0.0, min(1.0, 1.0 - age / 12.0)))
            except Exception:
                recency_vals.append(0.3)
        recency = sum(recency_vals) / len(recency_vals) if recency_vals else 0.3

        unique_sources = len({(p.get("source") or "").strip().lower() for p in papers if p.get("source")})
        diversity = min(1.0, unique_sources / 2.0)
        retrieval_cov = min(1.0, len(retrieved) / 4.0)

        score = 0.45 * volume + 0.25 * recency + 0.15 * diversity + 0.15 * retrieval_cov
        return max(0.0, min(1.0, round(score, 4)))
    
    def _simulated_search(self, query: str, max_results: int) -> List[Dict[str, str]]:
        """Simulated search results for testing"""
        sim_source = "arXiv" if "arxiv" in self.enabled_sources else "PubMed"
        return [
            {
                'title': f"Simulated Paper {i+1} for query: {query[:30]}...",
                'abstract': f"This is a simulated abstract discussing {query}. "
                           f"The study found significant results related to the research topic.",
                'authors': ['Smith J', 'Jones A'],
                'year': '2024',
                'pmid': f'sim_{i}',
                'evidence_id': f'sim_{i}',
                'source': sim_source,
                'url': 'https://pubmed.ncbi.nlm.nih.gov/simulated'
            }
            for i in range(min(max_results, 3))
        ]
    
    def _build_vector_store(self, papers: List[Dict[str, str]]) -> Any:
        """Build a vector store instance from papers without mutating shared state."""
        if not self.enable_vectorization:
            return None
        if (
            not LANGCHAIN_AVAILABLE
            or not self.use_real_api
            or self.embeddings is None
            or self.text_splitter is None
        ):
            return None
        try:
            documents = []
            for paper in papers:
                text = f"Title: {paper['title']}\n\nAbstract: {paper['abstract']}"
                metadata = {
                    'title': paper['title'],
                    'authors': ', '.join(paper.get('authors', [])),
                    'year': paper['year'],
                    'source': paper['source'],
                    'evidence_id': paper.get('evidence_id', ''),
                    'url': paper.get('url', '')
                }
                documents.append(Document(page_content=text, metadata=metadata))
            chunks = self.text_splitter.split_documents(documents)
            return FAISS.from_documents(chunks, self.embeddings)
        except Exception as e:
            print(f"  [RAG] Error building query-local vector store: {e}")
            return None

    def create_vector_store(self, papers: List[Dict[str, str]]) -> bool:
        """
        Create vector store from papers for semantic search
        
        Args:
            papers: List of paper dicts
            
        Returns:
            Success status
        """
        if not self.enable_vectorization:
            print("  [RAG] Skipping vectorization (disabled in stable mode)")
            return False

        if (
            not LANGCHAIN_AVAILABLE
            or not self.use_real_api
            or self.embeddings is None
            or self.text_splitter is None
        ):
            print("  [RAG] Skipping vectorization (LangChain not available)")
            return False
        
        try:
            store = self._build_vector_store(papers)
            if store is None:
                return False
            self.vector_store = store
            print(f"  [RAG] Created vector store from {len(papers)} papers")
            return True
        except Exception as e:
            print(f"  [RAG] Error creating vector store: {e}")
            return False
    
    def retrieve_relevant(self, 
                         query: str, 
                         top_k: int = 5,
                         vector_store: Any = None) -> List[Dict[str, Any]]:
        """
        Retrieve most relevant documents for query
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            List of relevant document dicts
        """
        active_store = vector_store if vector_store is not None else self.vector_store
        if not LANGCHAIN_AVAILABLE or active_store is None:
            return []
        
        try:
            # Semantic search
            results = active_store.similarity_search_with_score(query, k=top_k)
            
            relevant_docs = []
            for doc, score in results:
                relevant_docs.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'relevance_score': float(1 / (1 + score))  # Convert distance to similarity
                })
            
            print(f"  [RAG] Retrieved {len(relevant_docs)} relevant documents")
            return relevant_docs
            
        except Exception as e:
            print(f"  [RAG] Error retrieving documents: {e}")
            return []
    
    def search_and_retrieve(self,
                           query: str,
                           max_search_results: int = 10,
                           top_k_retrieve: int = 5) -> Dict[str, Any]:
        """
        Complete RAG pipeline: Search â†’ Vectorize â†’ Retrieve
        
        Args:
            query: Search query
            max_search_results: Max papers to search
            top_k_retrieve: Top K to retrieve after vectorization
            
        Returns:
            Dict with search results and retrieved docs
        """
        print(f"[RAG Pipeline] Starting for query: {query[:50]}...")
        
        # Step 1: Search
        rewrites_before = self.metrics.get("query_rewrites", 0)
        papers = self._search_multi_source(query, max_search_results)
        rewrite_delta = self.metrics.get("query_rewrites", 0) - rewrites_before
        
        if not papers:
            return {
                'search_results': [],
                'retrieved_docs': [],
                'summary': 'No papers found',
                'num_papers': 0,
                'num_retrieved': 0,
                'evidence_score': 0.0,
                'search_metadata': {
                    'sources': self._select_sources_for_query(query),
                    'query_rewrites': max(0, rewrite_delta),
                    'source_policy': self.get_source_policy_snapshot(),
                }
            }
        
        # Step 2: Vectorize (query-local store to avoid shared mutable-state contention)
        local_store = self._build_vector_store(papers)
        vectorized = local_store is not None
        
        # Step 3: Retrieve
        retrieved = []
        if vectorized:
            retrieved = self.retrieve_relevant(query, top_k_retrieve, vector_store=local_store)
        
        # Step 4: Summarize
        summary = self._create_summary(papers, retrieved)
        evidence_score = self._compute_evidence_score(papers, retrieved)
        source_names = sorted({p.get("source", "unknown") for p in papers})
        source_map: Dict[str, int] = {}
        for p in papers:
            src = (p.get("source") or "unknown").strip().lower()
            source_map[src] = source_map.get(src, 0) + 1
        
        return {
            'search_results': papers,
            'retrieved_docs': retrieved,
            'summary': summary,
            'num_papers': len(papers),
            'num_retrieved': len(retrieved),
            'evidence_score': evidence_score,
            'search_metadata': {
                'sources': source_names,
                'source_distribution': source_map,
                'query_rewrites': max(0, rewrite_delta),
                'source_policy': self.get_source_policy_snapshot(),
            }
        }
    
    def _create_summary(self, 
                       papers: List[Dict], 
                       retrieved: List[Dict]) -> str:
        """Create summary of literature findings"""
        
        if not papers:
            return "No literature found."
        
        sources = sorted({p.get("source", "unknown") for p in papers})
        summary_parts = [
            f"Retrieved {len(papers)} papers from {', '.join(sources)}.",
            f"\nKey papers include:"
        ]
        
        # Add top 3 paper titles
        for i, paper in enumerate(papers[:3], 1):
            authors_str = paper['authors'][0] if paper.get('authors') else 'Unknown'
            summary_parts.append(
                f"\n{i}. {paper['title'][:80]}... ({authors_str} et al., {paper['year']})"
            )
        
        if retrieved:
            summary_parts.append(f"\n\nMost relevant findings:")
            for i, doc in enumerate(retrieved[:2], 1):
                content_preview = doc['content'].replace('\n', ' ')[:150]
                summary_parts.append(f"\n{i}. {content_preview}...")
        
        return ''.join(summary_parts)


# Convenience functions for agents
def search_literature(query: str, max_results: int = 10) -> List[Dict[str, str]]:
    """
    Quick literature search function
    
    Args:
        query: Search query
        max_results: Max results
        
    Returns:
        List of papers
    """
    rag = RAGTools(use_real_api=True)
    results = rag.search_and_retrieve(
        query=query,
        max_search_results=max_results,
        top_k_retrieve=min(5, max_results),
    )
    return results.get("search_results", [])


def rag_pipeline(query: str) -> Dict[str, Any]:
    """
    Complete RAG pipeline
    
    Args:
        query: Search query
        
    Returns:
        RAG results with summary
    """
    rag = RAGTools(use_real_api=True)
    return rag.search_and_retrieve(query)


# Test function
def test_rag_tools():
    """Test RAG tools"""
    print("=" * 80)
    print("Testing RAG Tools")
    print("=" * 80)
    
    rag = RAGTools(use_real_api=True)
    
    # Test search
    print("\n[Test 1] PubMed Search")
    papers = rag.search_pubmed("acute myeloid leukemia treatment", max_results=5)
    print(f"Found {len(papers)} papers")
    
    if papers:
        print(f"\nFirst paper:")
        print(f"  Title: {papers[0]['title']}")
        print(f"  Authors: {', '.join(papers[0]['authors'])}")
        print(f"  Year: {papers[0]['year']}")
    
    # Test full pipeline
    print("\n[Test 2] Full RAG Pipeline")
    results = rag.search_and_retrieve(
        "AML epigenetic therapy",
        max_search_results=5,
        top_k_retrieve=3
    )
    
    print(f"\n{results['summary']}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    test_rag_tools()
