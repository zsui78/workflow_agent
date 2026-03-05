#------------------
##used by backend
#------------------
import operator
from typing import Annotated, TypedDict, Union, Dict, List, Any, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, ToolMessage, SystemMessage
import streamlit.components.v1 as components
import json
from urllib import request
import re
import pandas as pd
import io
import copy
import subprocess
import os
import ast
from langchain.agents import create_agent
import html

#support multi model with image 
import base64
import mimetypes


#------------------
##used by front end
##python -m streamlit run langchain_main.py
#------------------
import streamlit as st
from streamlit_flow import streamlit_flow
from streamlit_flow.elements import StreamlitFlowEdge, StreamlitFlowNode
# pip install streamlit-flow-component
# pip install -U streamlit_flow
from streamlit_flow.state import StreamlitFlowState


#############
##backend state and functions 
#############
class WorkflowState(TypedDict, total=False):
    history: Annotated[list, operator.add]
    next_node: str
    data: pd.DataFrame
    fragments: Annotated[dict, operator.or_]
    agent_output:str

PROCESS_FUNCTIONS = {}


# --------------------
# agent tool registry
# --------------------
from workflow_RAG_agent import (retriever_tool)

from dispute_agent_tools import (
    get_deal_id_master, get_PPI_knowledge_base, get_TXN, get_goals,get_credits, get_contract
)


TOOL_REGISTRY = {
    "get_deal_id_master": get_deal_id_master, 
    "get_PPI_knowledge_base": get_PPI_knowledge_base,
    "get_TXN": get_TXN,
    "get_goals": get_goals,
    "get_credits": get_credits,
    "get_contract": get_contract,
    "retriever_tool":retriever_tool,
}

# Tools available for agent nodes (UI + runtime)
AVAILABLE_AGENT_TOOLS = sorted(TOOL_REGISTRY.keys())


# --------------------
# Workflow persistence (save/load)
# --------------------
SAVED_WORKFLOW_DIR = os.path.join(os.getcwd(), 'saved_workflows')

def _ensure_saved_dir():
    os.makedirs(SAVED_WORKFLOW_DIR, exist_ok=True)

def flow_state_to_dict(flow_state: 'StreamlitFlowState') -> dict:
    """Serialize StreamlitFlowState to plain JSONable dict."""
    nodes = []
    for n in (flow_state.nodes or []):
        nodes.append({
            'id': getattr(n, 'id', None),
            'position': getattr(n, 'position', None),
            'data': getattr(n, 'data', None),
            'node_type': getattr(n, 'node_type', None),
            'source_position': getattr(n, 'source_position', None),
            'target_position': getattr(n, 'target_position', None),
            'connectable': getattr(n, 'connectable', None),
            'deletable': getattr(n, 'deletable', None),
            'selectable': getattr(n, 'selectable', None),
        })

    edges = []
    for e in (flow_state.edges or []):
        edges.append({
            'id': getattr(e, 'id', None) or f"{getattr(e,'source','')}->{getattr(e,'target','')}",
            'source': getattr(e, 'source', None),
            'target': getattr(e, 'target', None),
            'source_handle': getattr(e, 'source_handle', None),
            'target_handle': getattr(e, 'target_handle', None),
            'data': getattr(e, 'data', None),
            'edge_type': getattr(e, 'edge_type', None),
            'animated': getattr(e, 'animated', None),
            'label': getattr(e, 'label', None),
            'deletable': getattr(e, 'deletable', None),
        })

    return {'version': 1, 'nodes': nodes, 'edges': edges}

def dict_to_flow_state(payload: dict) -> 'StreamlitFlowState':
    """Deserialize plain dict into StreamlitFlowState."""
    payload = payload or {}
    nodes = []
    for n in payload.get('nodes', []) or []:
        nid = n.get('id')
        pos = n.get('position') or {'x': 0, 'y': 0}

        if isinstance(pos, dict):
            xy = (pos.get('x', 0), pos.get('y', 0))
        elif isinstance(pos, (list, tuple)) and len(pos) >= 2:
            xy = (pos[0], pos[1])
        else:
            xy = (0, 0)

        nodes.append(StreamlitFlowNode(
            nid,
            xy,
            n.get('data') or {},
            node_type=n.get('node_type') or 'default',
            source_position=n.get('source_position') or 'right',
            target_position=n.get('target_position') or 'left',
            connectable=bool(n.get('connectable', True)),
            deletable=bool(n.get('deletable', True)),
            selectable=bool(n.get('selectable', True)),
        ))

    edges = []
    for e in payload.get('edges', []) or []:
        edges.append(StreamlitFlowEdge(
            e.get('id') or f"{e.get('source','')}->{e.get('target','')}",
            e.get('source'),
            e.get('target'),
            source_handle=e.get('source_handle'),
            target_handle=e.get('target_handle'),
            data=e.get('data') or {},
            edge_type=e.get('edge_type') or 'default',
            animated=bool(e.get('animated', False)),
            label=e.get('label'),
            deletable=bool(e.get('deletable', True)),
        ))

    return StreamlitFlowState(nodes, edges)

def save_workflow_to_file(flow_state: 'StreamlitFlowState', name: str) -> str:
    _ensure_saved_dir()
    safe = (name or 'workflow').strip()
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', safe)
    if not safe.lower().endswith('.json'):
        safe += '.json'

    path = os.path.join(SAVED_WORKFLOW_DIR, safe)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(flow_state_to_dict(flow_state), f, ensure_ascii=False, indent=2)
    return path

def list_saved_workflows() -> List[str]:
    _ensure_saved_dir()
    files = [fn for fn in os.listdir(SAVED_WORKFLOW_DIR) if fn.lower().endswith('.json')]
    files.sort()
    return files

def load_workflow_from_file(filename: str) -> 'StreamlitFlowState':
    _ensure_saved_dir()
    path = os.path.join(SAVED_WORKFLOW_DIR, filename)
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    return dict_to_flow_state(payload)

# --------------------
# convertion of uploaded data to pd.DataFrame
# --------------------
def df_to_jsonable(df: pd.DataFrame) -> Any:
    """Convert a DataFrame into something JSON serializable."""
    # records is the most interoperable format for APIs
    return df.to_dict(orient="records")

def make_state_jsonable(state: dict) -> dict:
    """Return a JSON-serializable copy of WorkflowState."""
    safe = dict(state or {})
    data = safe.get("data", None)
    if isinstance(data, pd.DataFrame):
        safe["data"] = df_to_jsonable(data)
        safe["_data_format"] = "dataframe_records"

    # agent_output is already a string; keep as-is
    return safe

def coerce_to_dataframe(obj: Any) -> pd.DataFrame:
    """Convert common python objects to a pandas DataFrame."""
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        # single row
        return pd.DataFrame([obj])
    if isinstance(obj, list):
        # list of dicts or list-like rows
        try:
            return pd.DataFrame(obj)
        except Exception:
            return pd.DataFrame({"value": obj})
    # fallback: single value
    return pd.DataFrame({"value": [obj]})


def get_active_df(state: dict) -> pd.DataFrame:
    """Return branch-specific DataFrame if present (state['fragment']), else state['data']."""
    if state is None:
        return pd.DataFrame()
    data = state.get("data", None)
    if isinstance(data, pd.DataFrame):
        return data
    return coerce_to_dataframe(data)


def get_active_df_for(node_id: str, state: dict) -> pd.DataFrame:
    frags = state.get("fragments")
    if isinstance(frags, dict):
        
        # 1) exact match
        df = frags.get(node_id)
        if isinstance(df, pd.DataFrame):
            return df

        # 3) if there is exactly one DF fragment, assume it's the active one
        dfs = [v for v in frags.values() if isinstance(v, pd.DataFrame)]
        if len(dfs) == 1:
            return dfs[0]

    return get_active_df(state)


def parse_api_response_to_df(resp_bytes: bytes, content_type: str = "") -> pd.DataFrame:
    """
    Convert API response to a DataFrame.
    - If response is JSON -> DataFrame
    - If response is CSV/text -> DataFrame via read_csv
    """
    ct = (content_type or "").lower()

    # Try CSV first if content-type hints it
    if "text/csv" in ct or "application/csv" in ct:
        text = resp_bytes.decode("utf-8", errors="replace")
        return pd.read_csv(io.StringIO(text), keep_default_na=False, na_filter=False)

    # Try JSON
    text = resp_bytes.decode("utf-8", errors="replace").strip()
    try:
        obj = json.loads(text)
        return coerce_to_dataframe(obj)  # from your earlier DataFrame coercion helper
    except Exception:
        # Fallback: treat as CSV even if header missing/misconfigured
        return pd.read_csv(io.StringIO(text))


# --------------------
# Safe Data Transformation Expressions
# for single line expression
# --------------------
_ALLOWED_TRANSFORM_BUILTINS = {
    "len": len, "min": min, "max": max, "sum": sum, "abs": abs, "round": round,
}

class _SafeTransformValidator(ast.NodeVisitor):
    """
    Allow a constrained subset of Python expressions for DataFrame transforms.
    Expression runs with locals: df, pd, state
    """
    _allowed_nodes = (
        ast.Expression,
        ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare,
        ast.Name, ast.Load, ast.Constant,
        ast.Subscript, ast.Slice,
        ast.List, ast.Tuple, ast.Dict, ast.Set,
        ast.And, ast.Or, ast.Not,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
        ast.If, ast.In, ast.NotIn, ast.BitAnd, ast.BitOr, ast.Invert,
        ast.Attribute,  
        ast.Call,
        ast.IfExp,
        ast.keyword,
    )

    # allow calling a limited set of functions/methods commonly used in pandas transforms
    _allowed_df_methods = {
        "assign", "rename", "drop", "dropna", "fillna", "astype",
        "query", "sort_values", "sort_index",
        "merge", "join",
        "groupby", "agg", "pivot_table",
        "reset_index", "set_index",
        "head", "tail",
        "copy", "eval",
    }
    _allowed_pd_funcs = {
        "to_datetime", "to_numeric",
        "cut", "qcut",
        "concat",
    }
    _allowed_call_names = set(_ALLOWED_TRANSFORM_BUILTINS.keys())

    def generic_visit(self, node):
        if not isinstance(node, self._allowed_nodes):
            raise ValueError(f"Disallowed expression element: {type(node).__name__}")
        return super().generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        # Block dunder access like __class__, __dict__, etc.
        if node.attr.startswith("__"):
            raise ValueError("Dunder attribute access is not allowed.")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        # Allow builtins in allowlist: len(...), min(...), ...
        if isinstance(node.func, ast.Name):
            if node.func.id not in self._allowed_call_names:
                raise ValueError(f"Call to '{node.func.id}' is not allowed.")
        # Allow df.method(...)
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            base = node.func.value.id
            method = node.func.attr
            if base == "df":
                if method not in self._allowed_df_methods:
                    raise ValueError(f"df.{method}(...) is not allowed.")
            elif base == "pd":
                if method not in self._allowed_pd_funcs:
                    raise ValueError(f"pd.{method}(...) is not allowed.")
            else:
                if method not in self._allowed_df_methods:
                    raise ValueError(f"{method}(...) is not allowed.")
                #raise ValueError("Only calls on df/pd or safe builtins are allowed.")
        #else:
            #raise ValueError("Only calls on df/pd or safe builtins are allowed.")
        self.generic_visit(node)

def safe_eval_transform(expr: str, state: WorkflowState, node_id: str, uploaded_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Evaluate a pandas transformation expression.
    Names:
      - df: pandas DataFrame (copy of state['data'])
      - pd: pandas module
      - state: full workflow state
      - uploaded_df: optional DataFrame loaded from file_path or API GET (if provided)
    Expression should return a DataFrame (preferred). If it returns None, df is assumed mutated.
    """
    expr=html.unescape(expr)
    expr = (expr or "").strip()

    if not expr:
        #raise ValueError("Transformation expression is empty.")
        #return state.get("data")
        return get_active_df_for(node_id, state)

    tree = ast.parse(expr, mode="eval")
    _SafeTransformValidator().visit(tree)
    code = compile(tree, "<data_transformation>", "eval")

    #df0 = state.get("data")
    df0 = get_active_df_for(node_id, state)
    if df0 is None or not isinstance(df0, pd.DataFrame):
        df0 = pd.DataFrame()
    df = df0.copy()

    locals_ = {"df": df, "pd": pd, "state": state,"uploaded_df": uploaded_df, "data":df, "agent_output": state.get("agent_output") or "","history": state.get("history") or [],}
    result = eval(code, {"__builtins__": _ALLOWED_TRANSFORM_BUILTINS}, locals_)

    # If expression returned something, coerce it; else assume df mutated
    if result is None:
        return df
    return coerce_to_dataframe(result)


# --------------------
# Safe Data Transformation Expressions
# for multi lines block
# --------------------
class _SafeTransformBlockValidator(ast.NodeVisitor):
    """
    Allow a constrained subset of Python *statements* for multi-line DataFrame transforms.
    Runs with locals: df, pd, state
    Users should set `out = <df-like>` OR mutate df in-place.
    """
    _allowed_nodes = (
        ast.Module,
        ast.Expr,
        ast.Assign, ast.AnnAssign, ast.AugAssign,
        ast.Name, ast.Load, ast.Store,
        ast.Constant,
        ast.Subscript, ast.Slice,
        ast.List, ast.Tuple, ast.Dict, ast.Set,
        ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp,
        ast.And, ast.Or, ast.Not,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
        ast.If, ast.In, ast.NotIn, ast.BitAnd, ast.BitOr, ast.Invert,
        ast.Attribute,
        ast.Call,
        ast.keyword,
    )

    _allowed_df_methods = _SafeTransformValidator._allowed_df_methods
    _allowed_pd_funcs   = _SafeTransformValidator._allowed_pd_funcs
    _allowed_call_names = set(_ALLOWED_TRANSFORM_BUILTINS.keys())

    def generic_visit(self, node):
        if not isinstance(node, self._allowed_nodes):
            raise ValueError(f"Disallowed statement element: {type(node).__name__}")
        return super().generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith("__"):
            raise ValueError("Dunder attribute access is not allowed.")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id not in self._allowed_call_names:
                raise ValueError(f"Call to '{node.func.id}' is not allowed.")
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            base = node.func.value.id
            method = node.func.attr
            if base == "df":
                if method not in self._allowed_df_methods:
                    raise ValueError(f"df.{method}(...) is not allowed.")
            elif base == "pd":
                if method not in self._allowed_pd_funcs:
                    raise ValueError(f"pd.{method}(...) is not allowed.")
            else:
                # Allow method calls on intermediate objects only if method is in df allowlist
                if method not in self._allowed_df_methods:
                    raise ValueError(f"{method}(...) is not allowed.")
        self.generic_visit(node)

def safe_exec_transform(code_str: str, state: WorkflowState, node_id: str, uploaded_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Execute multi-line pandas transformation code.
    Available locals:
      - df: DataFrame copy of active fragment/data
      - pd: pandas
      - state: workflow state
      - uploaded_df: optional DataFrame loaded from file_path or API GET (if provided)
    Output convention:
      - If user sets `out`, use it
      - Else return mutated `df`
    """
    code_str = (code_str or "").strip()
    if not code_str:
        return get_active_df_for(node_id, state)

    code_str = html.unescape(code_str)

    tree = ast.parse(code_str, mode="exec")
    _SafeTransformBlockValidator().visit(tree)
    compiled = compile(tree, "<data_transformation_block>", "exec")

    df0 = get_active_df_for(node_id, state)
    if df0 is None or not isinstance(df0, pd.DataFrame):
        df0 = pd.DataFrame()
    df = df0.copy()

    locals_ = {"df": df, "pd": pd, "state": state, "out": None, "uploaded_df": uploaded_df}

    exec(compiled, {"__builtins__": _ALLOWED_TRANSFORM_BUILTINS}, locals_)

    result = locals_.get("out", None)
    if result is None:
        return df
    return coerce_to_dataframe(result)

##validate transform expression or block
def validate_transform_expr(expr: str) -> tuple[bool, str]:
    """Validate transform expression syntax + allowed AST subset for data_transformation."""
    expr = (expr or "").strip()
    if not expr:
        return True, "Empty transformation (no-op)."
    try:

        expr2 = html.unescape(expr)

        # Heuristic: if multi-line or contains ';' treat as exec-block
        is_block = ("\n" in expr2) or (";" in expr2)

        if is_block:
            tree = ast.parse(expr2, mode="exec")
            _SafeTransformBlockValidator().visit(tree)
            return True, "Block is valid."
        else:
            tree = ast.parse(expr2, mode="eval")
            _SafeTransformValidator().visit(tree)
            return True, "Expression is valid."

    except Exception as e:
        return False, str(e)
    
# --------------------
# create functions to be called in process node
# --------------------
def register_process_fn(name):
    def deco(fn):
        PROCESS_FUNCTIONS[name] = fn
        return fn
    return deco


@register_process_fn("make_order")
def make_order(state: WorkflowState, node_id: str):
    "make an order"
    df=get_active_df_for(node_id,state).copy()
    df["action"]='make an order'

    return {"history": ["function make_order called"], "fragments":{node_id: df}}

@register_process_fn("do_nothing")
def do_nothing(state: WorkflowState, node_id: str):
    "do nothing"
    df=get_active_df_for(node_id,state).copy()
    df["action"]='no action'
    return {"history": ["function do_nothing called"], "fragments":{node_id: df}}

@register_process_fn("run_promotion")
def run_promotion(state: WorkflowState, node_id: str):
    "run promotion"
    df=get_active_df_for(node_id,state).copy()
    df["action"]='run promotion'    
    return {"history": ["function run_promotion called"], "fragments":{node_id: df}}


# --------------------
# create process node
# --------------------
def infer_kind(node):
    d = node.data or {}
    if d.get("kind") in ("process", "agent","condition"):
        return d["kind"]
    content = (d.get("content") or "").lower()
    if content.startswith("process:"):
        return "process"
    if content.startswith("agent:"):
        return "agent"
    if content.startswith("condition:"):
        return "condition"
    #return "process"  # default

def call_api(api_url: str, api_key: str, payload: dict, http_method:str="POST") -> dict:
    
    def _json_default(o):
        try:
            import pandas as pd
            if isinstance(o, pd.DataFrame):
                return o.to_dict(orient="records")
        except Exception:
            pass
        return str(o)
    
    http_method = (http_method or "POST").upper()

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}" if api_key else ""}
    
    # POST/PUT/etc: send JSON body
    if http_method in ("POST", "PUT", "PATCH"):
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        req = request.Request(api_url, data=body, headers=headers, method=http_method)

    # GET: no body; optionally pass params via querystring if you want
    elif http_method == "GET":
        req = request.Request(api_url, headers=headers, method="GET")

    else:
        raise ValueError(f"Unsupported http_method: {http_method}")


    with request.urlopen(req, timeout=30) as resp:
        
        resp_bytes = resp.read()
        content_type = resp.headers.get("Content-Type", "")

        # If CSV, return as a special dict marker with raw bytes + content-type
        # (we'll parse in the process node to DataFrame)
        return {
            "_raw_bytes": resp_bytes,
            "_content_type": content_type
        }



def create_process_node(node_id: str, cfg: dict, successor_id: str | None):
    def node_func(state: WorkflowState):
        mode = (cfg or {}).get("process_mode", "api")


        fragments_mode = bool(state.get("fragments"))  # True if fragments dict has anything
        out_key = "fragments" if fragments_mode else "data"

        def _wrap(df: pd.DataFrame):
            if out_key == "fragments":
                target_key = successor_id or node_id
                return {"history": [f"Process[{node_id}] OK"], "fragments": {target_key: df, node_id:df}}
            return {"history": [f"Process[{node_id}] OK"], "data": df}


        if mode == "api":
            api_url = (cfg or {}).get("api_url") or ""
            api_key = (cfg or {}).get("api_key") or ""
            http_method = ((cfg or {}).get("http_method") or "POST").upper()
            if not api_url:
                return {"history": [f"Process[{node_id}] ERROR: api_url missing"]}

            payload = {
                "node_id": node_id,
                "state": make_state_jsonable(state), 
            }
            try:
                api_result = call_api(api_url, api_key, payload, http_method=http_method)
                
                # If raw bytes returned (CSV/unknown), parse into DF
                if isinstance(api_result, dict) and "_raw_bytes" in api_result:
                    df = parse_api_response_to_df(api_result["_raw_bytes"], api_result.get("_content_type", ""))
                    return _wrap(df)

                df=coerce_to_dataframe(api_result)
                return _wrap(df)
            except Exception as e:
                return {"history": [f"Process[{node_id}] API ERROR: {e}"]}

        elif mode == "function":  # function
            fn_name = (cfg or {}).get("function_name") or ""
            fn = PROCESS_FUNCTIONS.get(fn_name)
            
            if not fn:
                return {"history": [f"Process[{node_id}] ERROR: unknown function '{fn_name}'"]}

            try:
                result=fn(state, node_id)
                


                if isinstance(result, dict) :
                    updated_fields = set(result.keys())
                    patch = dict(result)

                    target_key = successor_id or node_id
                    patch.setdefault("fragments", {})
                    # if function returned node_id, also copy to successor
                    if node_id in patch["fragments"] and target_key not in patch["fragments"]:
                        patch["fragments"][target_key] = patch["fragments"][node_id]


                return patch

            except Exception as e:
                return {"history": [f"Process[{node_id}] FUNCTION ERROR: {e}"]}
        elif mode=="upload" and False:
            # upload mode is merged into data transformation
            file_path = resolve_file_path((cfg or {}).get("file_path") or "")
            if not file_path:
                return {"history": [f"Process[{node_id}] ERROR: file_path missing"]}
            try:
                csv_df = pd.read_csv(file_path, keep_default_na=False, na_filter=False)
                return _wrap(coerce_to_dataframe(csv_df))
                #return {"history": [f"Process[{node_id}] upload OK"], data_str: coerce_to_dataframe(csv_df)}
            except Exception as e:
                return {"history": [f"Process[{node_id}] upload ERROR: {e}"]}
            
        elif mode == "data_transformation":
            # data upload and transformation unified
            #Upload source: file_path (CSV) OR API GET (CSV/JSON)
            # - if no upload source: transform existing df only
            # - if transform_expr empty: upload only
            # - if both upload + transform: uploaded_df available for merge/join/etc.
            # Upload via file_path (preferred if both are set)

            raw_path = (cfg or {}).get("file_path") or (cfg or {}).get("path_file") or ""
            file_path = resolve_file_path(raw_path) if raw_path else ""

            # Upload via API GET (used if file_path is empty)
            upload_api_url = (cfg or {}).get("upload_api_url") or ""
            upload_api_key = (cfg or {}).get("upload_api_key") or ""

            expr = (cfg or {}).get("transform_expr") or ""
            uploaded_df = None


            if file_path:
                uploaded_df = pd.read_csv(file_path, keep_default_na=False, na_filter=False)
                uploaded_df = coerce_to_dataframe(uploaded_df)

            elif upload_api_url:
                # Reuse call_api() with GET. Response parsed by parse_api_response_to_df().
                api_result = call_api(upload_api_url, upload_api_key, payload={}, http_method="GET")
                if isinstance(api_result, dict) and "_raw_bytes" in api_result:
                    uploaded_df = parse_api_response_to_df(api_result["_raw_bytes"], api_result.get("_content_type", ""))
                    uploaded_df = coerce_to_dataframe(uploaded_df)
                else:
                    uploaded_df = coerce_to_dataframe(api_result)

            expr2 = (expr or "").strip()
            # Case: upload-only (no transform code)
            if uploaded_df is not None and expr2 in ("","df", "data"):
                return _wrap(uploaded_df)

            # Otherwise: transform existing df (with uploaded_df available if present)
            try:
                # choose exec for multi-line, eval for single-line
                
                if ("\n" in expr2) or (";" in expr2):
                    out_df = safe_exec_transform(expr2, state, node_id,uploaded_df=uploaded_df)
                elif "out" in expr2:
                    expr2 = expr2 + "\n"
                    out_df = safe_exec_transform(expr2, state, node_id,uploaded_df=uploaded_df)
                else:
                    out_df = safe_eval_transform(expr2, state, node_id,uploaded_df=uploaded_df)
                
                return _wrap(out_df)
            except Exception as e:
                return {"history": [f"Process[{node_id}] data_transformation ERROR: {e}"]}

    return node_func


# --------------------
# create agent node
# --------------------

def print_stream(agent, user_prompt):
    agent_message=""
    return_message=""
    for chunk in agent.stream({"messages": HumanMessage(content=user_prompt)}, stream_mode="values"):
    # Each chunk contains the full state at that point
        latest_message = chunk["messages"][-1]
        #latest_message.pretty_print()

        if isinstance(latest_message,HumanMessage):
            #print(f"You: {latest_message.content}")
            agent_message=agent_message+f"You: {latest_message.content}"
        elif isinstance(latest_message,AIMessage):
            print(f"Agent: {latest_message.content}")
            return_message=return_message+latest_message.content
            agent_message=agent_message+f"agent: {latest_message.content}"
            for call in getattr(latest_message,"tool_calls",[]) or []:
                tool_id=call.get("id")
                tool_name=call.get("name")
                tool_args=call.get("args")
                print(f"Calling tools: name={tool_name}, args={tool_args}")
                agent_message=agent_message+f"Calling tools: id={tool_id}, name={tool_name}, args={tool_args}"
        elif isinstance(latest_message,ToolMessage):
            print(f"Tools ({latest_message.name}): {latest_message.content}")
            agent_message=agent_message+f"Tools ({latest_message.name}): {latest_message.content}"

        agent_message=agent_message+"\n"

    #only return AIMessage
    return return_message

def create_agent_node(node_id: str, system_prompt: str, tools: List[str], add_data:int,  data_rows: int, next_id: str | None):
    def agent_func(state: WorkflowState):
        # Load environment variables (OPENAI_API_KEY, etc.)
        load_dotenv()

        # Initialize model and bind tools
        resolved_tools = []
        for t in (tools or []):
            # tool names are stored as strings from UI
            if isinstance(t, str):
                tt = t.strip()
                if tt in TOOL_REGISTRY:
                    resolved_tools.append(TOOL_REGISTRY[tt])
                else:
                    # unknown tool name -> ignore or record in history
                    pass
            else:
                # already a tool object
                resolved_tools.append(t)

        if False:
            llm = ChatOpenAI(model="gpt-4o-mini")
        else:
            api_key = os.getenv("LITELLM_API_KEY")
            api_base = os.getenv("LITELLM_API_BASE")
            model = os.getenv("LITELLM_MODEL")

            llm=ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=api_base,
                streaming=True,          # keep if you already stream
                temperature=0,
            )

        prev_agent_output = state.get("agent_output", "") or ""

        #data = state.get("data")
        data = get_active_df_for(node_id,state)

        fragments_mode = bool(state.get("fragments"))  # True if fragments dict has anything
        out_key = "fragments" if fragments_mode else "data"
    
        if data is not None:
            if data_rows is not None:
                sample_data=data.head(10).to_markdown(index=False)
            else: 
                sample_data=data.head(data_rows).to_markdown(index=False)

        full_prompt=system_prompt

        add_data_flag = 0 if str(add_data).lower() in ("0","no","false","none","") else 1
        if add_data_flag==0:
            user_prompt="show me your answers"
        else:
            
            df_context = ""
            if isinstance(data, pd.DataFrame) and not data.empty:
                df_context = f"""
                    DATAFRAME SCHEMA: {list(data.columns)}
                    ROWS: {len(data)}
                    SAMPLE:
                    {sample_data}
                    """

            user_prompt = f"""Analyze the workflow dataframe and produce the expected output.

            Here is the upstream workflow data you must use:
            {df_context}
            """
            
        if prev_agent_output:
            full_prompt += f"""
                ## Previous Agent Output:\n"
                {prev_agent_output}\n"
            """

        messages = [SystemMessage(content=full_prompt)]
        #print(full_prompt)
        try:
            # Invoke model
            agent=create_agent(
                    model=llm,
                    tools=resolved_tools,
                    system_prompt=full_prompt,)
            
            #get AI_message only in response. 
            response=print_stream(agent,user_prompt)

            # Normalize response content
            content = getattr(response, "content", str(response))
            target_key = next_id or node_id
            if out_key == "fragments":
                return {
                    "history": [f"Agent[{node_id}] executed"],
                    "agent_output": content,
                    "fragments": {target_key: data, node_id: data},
                }
            else:
                return {
                    "history": [f"Agent[{node_id}] executed"],
                    "agent_output": content,
                    "data": data,
                }

        except Exception as e:
            return {
                "history": [f"Agent[{node_id}] ERROR: {e}"]
            }
            

    return agent_func


# --------------------
# create condition node
# --------------------
_ALLOWED_BUILTINS = {"len": len, "any": any, "all": all, "min": min, "max": max, "sum": sum}

class _SafeExprValidator(ast.NodeVisitor):
    """Allow a small, safe subset of Python expressions for condition evaluation."""
    _allowed_nodes = (
    ast.Expression, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare,
    ast.Name, ast.Load, ast.Constant, ast.Subscript, ast.Attribute,
    ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.And, ast.Or, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
    ast.Call,
    )

    _allowed_call_names = set(_ALLOWED_BUILTINS.keys())

    def generic_visit(self, node):
        if not isinstance(node, self._allowed_nodes):
            raise ValueError(f"Disallowed expression element: {type(node).__name__}")
        return super().generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in self._allowed_call_names:
            raise ValueError("Only calls to safe builtins are allowed (len/any/all/min/max/sum).")
        self.generic_visit(node)


def safe_eval_condition(expr: str, state: WorkflowState) -> bool:
    """Evaluate a boolean expression against the workflow state.

    Available names:
    - state: the full WorkflowState
    - data: state.get('data', {})
    - history: state.get('history', [])
    - agent_output: state.get('agent_output','')
    - next_node: state.get('next_node', '')
    """
    expr = (expr or "").strip()
    expr = html.unescape(expr)
    if not expr:
        return True
    tree = ast.parse(expr, mode="eval")
    _SafeExprValidator().visit(tree)
    code = compile(tree, "<condition>", "eval")
    df = get_active_df(state)
    locals_ = {
        "state": state,
        "df":df,
        "data":df,
        #"data": state.get("data") if state.get("data") is not None else pd.DataFrame(),
        "agent_output": state.get("agent_output") or "",
        "history": state.get("history") or [],
        "fragments": state.get("fragments") or {},
        "next_node": state.get("next_node") or "",
    }
    return bool(eval(code, {"__builtins__": _ALLOWED_BUILTINS}, locals_))


def create_condition_node(node_id: str, condition_expr: str):
    def cond_node(state: WorkflowState):
        fragments_mode = bool(state.get("fragments"))  # True if fragments dict has anything
        out_key = "fragments" if fragments_mode else "data"
        df=get_active_df_for(node_id,state)
        def _wrap(df: pd.DataFrame):
            if out_key == "fragments":
                target_key = node_id
                return {"history": [f"Condition[{node_id}] evaluated"], "fragments": {target_key: df}}
            return {"history": [f"Condition[{node_id}] evaluated"], "data": df}
        return _wrap(df)
    return cond_node


def _pick_condition_targets(node_id: str, flow_edges, node_data: dict):
    """Return (true_target, false_target) for a condition node.

    Priority:
    1) node_data true_target/false_target
    2) first two outbound edges (stable order)
    """
    outgoing = [e for e in flow_edges if getattr(e, 'source', None) == node_id]
    outgoing.sort(key=lambda e: getattr(e, 'id', '') or f"{getattr(e,'source','')}->{getattr(e,'target','')}")
    tt = (node_data or {}).get('true_target')
    ft = (node_data or {}).get('false_target')
    if tt and ft:
        return tt, ft
    targets = [getattr(e, 'target', None) for e in outgoing if getattr(e, 'target', None)]
    if len(targets) >= 2:
        return targets[0], targets[1]
    if len(targets) == 1:
        return targets[0], 'END'
    return 'END', 'END'

#only allow two out edges (true and false) for condition node
def enforce_condition_out_degree(flow_state, max_out: int = 2):
    """Ensure condition nodes have at most `max_out` outbound edges."""
    kinds = {n.id: (n.data or {}).get('kind') for n in flow_state.nodes}
    cleaned = []
    outbound_counts = {}
    for e in flow_state.edges:
        src = getattr(e, 'source', None)
        if kinds.get(src) == 'condition':
            outbound_counts[src] = outbound_counts.get(src, 0) + 1
            if outbound_counts[src] > max_out:
                continue
        cleaned.append(e)
    flow_state.edges = cleaned

#only allow one edge for non-condition node
def enforce_process_out_degree(flow_state, max_out=1):
    kinds = {n.id: (n.data or {}).get("kind") for n in flow_state.nodes}
    counts = {}

    cleaned = []
    for e in flow_state.edges:
        src = getattr(e, "source", None)
        if kinds.get(src) in ("process","agent"):
            counts[src] = counts.get(src, 0) + 1
            if counts[src] > max_out:
                continue
        cleaned.append(e)

    flow_state.edges = cleaned


def sync_condition_edges_with_node_targets(flow_state):
    """Ensure condition edges labels (and ordering) match node.data true_target/false_target."""
    node_by_id = {n.id: n for n in (flow_state.nodes or [])}
    kinds = {n.id: (n.data or {}).get("kind") for n in (flow_state.nodes or [])}

    # group edges by source
    edges_by_src = {}
    for e in (flow_state.edges or []):
        src = getattr(e, "source", None)
        if src:
            edges_by_src.setdefault(src, []).append(e)

    for src, edges in edges_by_src.items():
        if kinds.get(src) != "condition":
            continue

        nd = (node_by_id.get(src).data or {}) if node_by_id.get(src) else {}
        tt = nd.get("true_target")
        ft = nd.get("false_target")

        # Clear labels for this condition node’s outgoing edges
        if tt and ft:
            for e in edges:
                setattr(e, "label", None)

        # Label edges by matching targets
        true_edge = None
        false_edge = None
        for e in edges:
            tgt = getattr(e, "target", None)
            if tt and tgt == tt:
                true_edge = e
                setattr(e, "label", "True")
            elif ft and tgt == ft:
                false_edge = e
                setattr(e, "label", "False")

        # Fallback labeling if something is missing
        unlabeled = [e for e in edges if not getattr(e, "label", None)]
        unlabeled.sort(key=lambda e: getattr(e, "id", "") or f"{getattr(e,'source','')}-{getattr(e,'target','')}")

        if true_edge is None and unlabeled:
            setattr(unlabeled[0], "label", "True")
            true_edge = unlabeled[0]
            unlabeled = unlabeled[1:]
        if false_edge is None and unlabeled:
            setattr(unlabeled[0], "label", "False")
            false_edge = unlabeled[0]

        # Optional: reorder so True edge is first, False edge second (stable UI + stable pick fallback)
        ordered = []
        if true_edge and true_edge in edges:
            ordered.append(true_edge)
        if false_edge and false_edge in edges and false_edge not in ordered:
            ordered.append(false_edge)
        for e in edges:
            if e not in ordered:
                ordered.append(e)

        # rewrite flow_state.edges preserving other edges’ relative order
        # (replace only this src’s edges in the list)
        new_edges = []
        for e in flow_state.edges:
            if getattr(e, "source", None) == src:
                continue
            new_edges.append(e)
        new_edges.extend(ordered)
        flow_state.edges = new_edges


def init_condition_targets_from_edge_labels(flow_state):
    """If condition node lacks true_target/false_target, infer them from outgoing edge labels."""
    nodes = {n.id: n for n in (flow_state.nodes or [])}
    kinds = {n.id: (n.data or {}).get("kind") for n in (flow_state.nodes or [])}

    for n_id, n in nodes.items():
        if kinds.get(n_id) != "condition":
            continue
        data = n.data or {}

        # Only fill missing ones; don't overwrite user choices
        need_tt = not data.get("true_target")
        need_ft = not data.get("false_target")
        if not (need_tt or need_ft):
            continue

        outgoing = [e for e in (flow_state.edges or []) if getattr(e, "source", None) == n_id]
        for e in outgoing:
            lab = (getattr(e, "label", "") or getattr(e, "condition", "") or "").strip().lower()
            tgt = getattr(e, "target", None)
            if not tgt:
                continue
            if need_tt and lab == "true":
                data["true_target"] = tgt
                need_tt = False
            elif need_ft and lab == "false":
                data["false_target"] = tgt
                need_ft = False

        n.data = data


def label_condition_edges(flow_state):
    """Label outbound edges from condition nodes as True/False in stable order."""
    kinds = {n.id: (n.data or {}).get('kind') for n in flow_state.nodes}
    node_data_by_id = {n.id: (n.data or {}) for n in flow_state.nodes}

    # group outgoing edges for each condition node
    by_src = {}
    for e in flow_state.edges:
        src = getattr(e, "source", None)
        if kinds.get(src) == "condition":
            by_src.setdefault(src, []).append(e)

    # label in stable order (same sorting you use in _pick_condition_targets)
    
    for src, edges in by_src.items():
        nd = node_data_by_id.get(src, {}) or {}
        tt = nd.get("true_target")
        ft = nd.get("false_target")

        # Clear existing labels first (optional but helps avoid stale UI)
        if not nd.get("true_target") or not nd.get("false_target"):
            for e in edges:
                setattr(e, "label", None)

        # If node has explicit targets, label by matching target node id
        if tt or ft:
            for e in edges:
                tgt = getattr(e, "target", None)
                if tt and tgt == tt:
                    setattr(e, "label", "True")
                elif ft and tgt == ft:
                    setattr(e, "label", "False")

            # If for any reason one is missing (e.g., dangling edge), fall back for unlabeled edges
            unlabeled = [e for e in edges if not getattr(e, "label", None)]
            unlabeled.sort(key=lambda e: getattr(e, "id", "") or f"{getattr(e,'source','')}-{getattr(e,'target','')}")
            if unlabeled:
                # assign remaining labels consistently
                if not any(getattr(e, "label", None) == "True" for e in edges):
                    setattr(unlabeled[0], "label", "True")
                    unlabeled = unlabeled[1:]
                if unlabeled and not any(getattr(e, "label", None) == "False" for e in edges):
                    setattr(unlabeled[0], "label", "False")
            continue

        # Otherwise (no explicit targets), fallback to stable order
        edges.sort(key=lambda e: getattr(e, "id", "") or f"{getattr(e,'source','')}-{getattr(e,'target','')}")
        if len(edges) >= 1:
            setattr(edges[0], "label", "True")
        if len(edges) >= 2:
            setattr(edges[1], "label", "False")


def validate_condition_expr(expr: str) -> tuple[bool, str]:
    """Validate condition expression syntax + allowed AST subset."""
    expr = (expr or "").strip()
    if not expr:
        return True, "Empty condition (always True)."
    try:
        tree = ast.parse(expr, mode="eval")
        _SafeExprValidator().visit(tree)
        return True, "Expression is valid."
    except Exception as e:
        return False, str(e)

# --------------------
# Backend: LangGraph Compiler 
# --------------------
def build_graph_from_canvas(flow_nodes, flow_edges):
    workflow = StateGraph(WorkflowState)
    condition_expr_by_id = {}
    condition_ids = set()
    condition_mode_by_id = {}

    
    condition_ids = {
        n.id for n in flow_nodes
        if (n.data or {}).get("kind") == "condition"
    }

    # to find next node 

    def build_successor_map(flow_edges, condition_ids):
        edges = sorted(
            flow_edges,
            key=lambda e: getattr(e, "id", "") or f"{getattr(e,'source','')}-{getattr(e,'target','')}"
        )

        succ = {}
        for e in edges:
            src = getattr(e, "source", None)
            tgt = getattr(e, "target", None)

            if not src or not tgt:
                continue
            if src in condition_ids:
                continue
            if src in ("START", "END") or tgt in ("START",):
                continue

            # enforce linear successor
            succ[src] = tgt

        return succ

    successor_by_src = build_successor_map(flow_edges, condition_ids)

    # add nodes
    for n in flow_nodes:
        if n.id in ["START", "END"]:
            continue

        kind = (n.data or {}).get("kind", "process")  
        if kind == "process":
            spec = (n.data or {})
            workflow.add_node(n.id, create_process_node(n.id, spec, successor_by_src.get(n.id)))
        elif kind == "agent":
            prompt = (n.data or {}).get("system_prompt", "")
            tools = (n.data or {}).get("tools", [])
            add_data = (n.data or {}).get("add_data", [])
            workflow.add_node(n.id, create_agent_node(n.id, prompt, tools, add_data,10, successor_by_src.get(n.id)))
        elif kind == "condition":
            expr = (n.data or {}).get("condition_expr", "")
            mode = (n.data or {}).get("condition_mode", "route")
            condition_expr_by_id[n.id] = expr
            condition_mode_by_id[n.id] = mode
            condition_ids.add(n.id)
            workflow.add_node(n.id, create_condition_node(n.id, expr))
        else:
            workflow.add_node(n.id, create_process_node(n.id, (n.data or {}),successor_by_src.get(n.id)))

    
    
    # add edges 
    for e in flow_edges:
        if e.source in condition_ids:
            continue
        src = START if e.source == "START" else e.source
        tgt = END if e.target == "END" else e.target
        workflow.add_edge(src, tgt)
    # add conditional edges (2-way true/false)
    for cid in condition_ids:
        node = next((n for n in flow_nodes if n.id == cid), None)
        node_data = (node.data or {}) if node else {}
        true_tgt, false_tgt = _pick_condition_targets(cid, flow_edges, node_data)

        def _make_router(expr: str):
            def _route(state: WorkflowState):
                try:
                    return "true" if safe_eval_condition(expr, state) else "false"
                except Exception as e:
                    # record why it failed
                    hist = state.get("history") or []
                    hist = hist + [f"Condition eval ERROR: {e} | expr={expr!r}"]
                    state["history"] = hist
                    return "false"

            return _route
        
        mode = (condition_mode_by_id.get(cid) or 'route').lower()

        if mode in ('split','split_send','split_send_api','send','fanout'):
            def _make_split_router(expr: str, true_target: str, false_target: str, _cid=cid):
                def _route(state: WorkflowState):
                    df = get_active_df_for(_cid,state)
                    df_true = df
                    df_false = df.iloc[0:0].copy()
                    try:
                        expr2 = (expr or '').strip()
                        if expr2:
                            tree = ast.parse(expr2, mode='eval')
                            _SafeExprValidator().visit(tree)
                            code = compile(tree, '<condition_split>', 'eval')
                            locals_ = {
                                'state': state,
                                'df':df,
                                'data': df,
                                'agent_output': state.get('agent_output') or '',
                                'history': state.get('history') or [],
                                'next_node': state.get('next_node') or '',
                            }
                            val = eval(code, {'__builtins__': _ALLOWED_BUILTINS}, locals_)
                            import numpy as np
                            if isinstance(val, (bool, int)) and not hasattr(val, 'shape'):
                                if bool(val):
                                    df_true, df_false = df, df.iloc[0:0].copy()
                                else:
                                    df_true, df_false = df.iloc[0:0].copy(), df
                            elif hasattr(val, 'dtype') or isinstance(val, (list, tuple, np.ndarray)):
                                mask = val
                                if hasattr(mask, 'to_numpy'):
                                    mask = mask.to_numpy()
                                mask = np.asarray(mask).astype(bool)
                                if mask.shape[0] != len(df):
                                    raise ValueError(f'mask length {mask.shape[0]} != df length {len(df)}')
                                df_true = df.loc[mask].copy()
                                df_false = df.loc[~mask].copy()
                            elif isinstance(val, pd.DataFrame):
                                df_true = val
                                df_false = df.drop(df_true.index, errors='ignore').copy()
                            else:
                                if bool(val):
                                    df_true, df_false = df, df.iloc[0:0].copy()
                                else:
                                    df_true, df_false = df.iloc[0:0].copy(), df
                    except Exception as e:
                        hist = state.get('history') or []
                        hist = hist + [f"Condition split ERROR: {e} expr={expr!r}"]
                        state['history'] = hist
                        df_true, df_false = df.iloc[0:0].copy(), df
                    t = END if true_target == 'END' else true_target
                    f = END if false_target == 'END' else false_target
                    return [
                        Send(t, {'history': [f"Condition[{_cid}] split -> TRUE rows={len(df_true)}"], 'fragments': {t: df_true, _cid:df_true}}),
                        Send(f, {'history': [f"Condition[{_cid}] split -> FALSE rows={len(df_false)}"], "fragments": {f: df_false, _cid: df_false}}),
                    ]
                return _route
            workflow.add_conditional_edges(
                cid,
                _make_split_router(condition_expr_by_id.get(cid, ''), true_tgt, false_tgt),
            )

        else:
            workflow.add_conditional_edges(
                cid,
                _make_router(condition_expr_by_id.get(cid, "")),
                {
                    "true": END if true_tgt == "END" else true_tgt,
                    "false": END if false_tgt == "END" else false_tgt,
                },
            )

    return workflow.compile()


# --------------------
# Backend: generate workflow using prompt
# --------------------     
def extract_first_json_object(text: str) -> str:
    """
    Extract the first top-level JSON object {...} from a string,
    tolerating markdown fences and surrounding text.
    """
    if not text:
        raise ValueError("LLM returned empty response")

    # Remove common markdown code fences
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    # Find first '{' and then balance braces
    start = t.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in LLM output. Head: {t[:120]!r}")

    brace = 0
    in_str = False
    esc = False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
                if brace == 0:
                    return t[start:i+1]

    raise ValueError("Unbalanced JSON braces in LLM output")

def llm_generate_workflow_spec(user_text: str, image_bytes: bytes | None = None, image_mime: str | None = None) -> dict:
    """
    Convert free-form workflow description into workflow spec JSON.
    Returns a dict with keys: version, nodes, edges.
    """
    load_dotenv()
    api_key = os.getenv("LITELLM_API_KEY")
    api_base = os.getenv("LITELLM_API_BASE")
    model = os.getenv("LITELLM_MODEL")

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=api_base,
        temperature=0,
    )

    allowed_tools = AVAILABLE_AGENT_TOOLS  
    allowed_process_modes = ["api", "function", "data_transformation"]
    allowed_condition_modes = ["route", "split"]

    system = f"""
You are a workflow compiler. Output MUST be valid JSON ONLY (no markdown).
Create a full workflow spec with nodes + edges.

Rules:
- Node kinds (kind): process|agent|condition
- START and END are reserved node ids; include edges from START and to END.
- process.process_mode must be one of {allowed_process_modes}
- condition.condition_mode must be one of {allowed_condition_modes}
- agent.tools must be a subset of: {allowed_tools}
- For process nodes, there is ONLY ONE input edge and ONE output edge. No merge or split using process node. There are several process modes (process_mode):
  - api: apply process through api, require api_url, api_key, and http_method (POST recommended)
  - function: apply functions to the data, require function_name
  - data_transformation: upload data and transform data
        - upload data through local file_path or through api using upload_api_url/upload_api_key, 
        - do the data transformation using pandas dataframe expression defined in transform_expr. 
            - transform_expr MUST be EITHER:
                (A) a SINGLE-LINE PYTHON EXPRESSION that returns a DataFrame, OR
                (B) a MULTI-LINE PYTHON BLOCK that assigns the final DataFrame to a variable named out.
            - IMPORTANT:
                - If transform_expr is single-line: it MUST NOT contain "=" anywhere (no assignments). It MUST NOT start with "out".
                Example OK: "uploaded_df.query('demand > 990')"
                Example OK: "df.query('demand > inv')"
                Example BAD: "out = uploaded_df.query('demand > 990')"
                - If you need assignment(s), you MUST make it multi-line and end with "out = <dataframe>" on its own line.
                Example OK (block):
                    "tmp = uploaded_df.query('demand > 990')\nout = tmp"
                - When combining conditions on pandas columns, do not use & or |. Prefer df.query("A and B") and then index by .index for .loc updates
                - "if..:" statement is NOT allowed in the expression
                - DO NOT use read data in transform_expr.
                - DO NOT use Lambda function  

- For condition node, there is ONLY ONE input edge and up to TWO output edges:
  - Provide two outgoing edges from the condition node labeled True and False OR include true_target/false_target fields.
  - use 'split' for condition_mode if to split the data to two different branches. use 'route' for condition_mode for single route based on condition
  - for the output edges with source from condition node, set 'label' to true if the target node is true_target, set 'label' to false if target node is false_target
  - Condition expression defined in condition_expr, follow rules below:
    - Use `df` as the active pandas DataFrame
    - Other available variables:
    - agent_output (string)
    - history (list of strings)
    - state (full workflow state)
    - `data` is accepted as an alias of `df` but should not be used in new workflows
    - condition expression CANNOT BE EMPTY
- For agent node, create system_prompt that can solve the problem, and set add_data to yes if to need to work on data
- Keep ids short, unique, alphanumeric/underscore. 
Return JSON with shape: {{ "version": 1, "nodes": [...], "edges": [...] }}
Output rules (must follow):
- Output MUST be valid JSON only.
- Do NOT wrap in ``` fences.
- Do NOT include any text before/after the JSON.
- The first character MUST be {{ and the last character MUST be }}.
- No comments, no trailing commas.
- Do NOT create node that is not asked. 
- DO NOT use data in the sample below to create workflow
Example of json spec for your reference for the json strucuture only (DO NOT use data in the sample below to create workflow):
{{
  "version": 1,
  "nodes": [
    {{
      "id": "START",
      "kind": "start"
    }},
    {{
      "id": "load_data",
      "kind": "process",
      "process_mode": "data_transformation",
      "upload_api_url": "xxxxx",
      "transform_expr": "xxxx"
    }},
    {{
      "id": "split_condition",
      "kind": "condition",
      "condition_mode": "split",
      "condition_expr": "xxx == yyy"
    }},
    {{
      "id": "action1",
      "kind": "process",
      "process_mode": "data_transformation",
      "transform_expr": "xxxx"
    }},
    {{
      "id": "action2",
      "kind": "process",
      "process_mode": "data_transformation",
      "transform_expr": "dxxxx"
    }},
    {{
      "id": "END",
      "kind": "end"
    }}
  ],
  "edges": [
    {{
      "source": "START",
      "target": "load_data"
    }},
    {{
      "source": "load_filter_projinv",
      "target": "split_condition"
    }},
    {{
      "source": "split_condition",
      "target": "action1",
      "label": "true"
    }},
    {{
      "source": "split_condition",
      "target": "action2",
      "label": "false"
    }},
    {{
      "source": "action1",
      "target": "END"
    }},
    {{
      "source": "action2",
      "target": "END"
    }}
  ]
}}

"""
    #multimodal human content
    human_content = [{"type": "text", "text": user_text.strip()}]

    if image_bytes:
        # default mime if not provided
        mime = image_mime or "image/png"
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime};base64,{b64}"
        human_content.append({
            "type": "image_url",
            "image_url": {"url": data_url, "detail": "auto"}
        })

    msg = [
        SystemMessage(content=system),
        HumanMessage(content=human_content)     #for multimodal, use human_content instead of user_text.strip()
    ]

    resp = llm.invoke(msg)
    raw = (resp.content or "").strip()
    json_str = extract_first_json_object(raw)

    #print(json_str)
    return json.loads(json_str)


def normalize_transform_expr(expr: str) -> str:
    """Coerce common LLM mistakes into valid transform_expr form."""
    if not expr:
        return expr
    expr2 = html.unescape(expr).strip()

    # If it's a single-line assignment to out, convert to expression.
    # Example: "out = uploaded_df.query('demand > 990')" -> "uploaded_df.query('demand > 990')"
    m = re.match(r"^out\s*=\s*(.+)$", expr2)
    if m and ("\n" not in expr2) and (";" not in expr2):
        return m.group(1).strip()

    # If it contains "out =" but is still single-line, force block mode by appending newline
    # (so ast.parse(mode="exec") will accept it).
    if ("out" in expr2) and ("=" in expr2) and ("\n" not in expr2) and (";" not in expr2):
        return expr2 + "\n"

    return expr2

def validate_expressions_on_canvas(flow_state) -> tuple[bool, list[str]]:
    """Validate transform_expr and condition_expr for nodes on the canvas."""
    errors = []
    for n in (flow_state.nodes or []):
        if n.id in ("START", "END"):
            continue
        data = n.data or {}
        kind = (data.get("kind") or "").lower()

        if kind == "process" and (data.get("process_mode") or "").lower() == "data_transformation":
            expr = (data.get("transform_expr") or "").strip()
            ok, msg = validate_transform_expr(expr)
            if not ok:
                errors.append(f"Node '{n.id}' transform_expr invalid: {msg}")

        if kind == "condition":
            expr = (data.get("condition_expr") or "").strip()
            ok, msg = validate_condition_expr(expr)
            if not ok:
                errors.append(f"Node '{n.id}' condition_expr invalid: {msg}")

    return (len(errors) == 0), errors

def validate_and_normalize_spec(spec: dict) -> tuple[bool, str, dict]:
    if not isinstance(spec, dict):
        return False, "Spec is not a JSON object.", {}


    # silently drop START / END if LLM included them
    spec["nodes"] = [
        n for n in spec.get("nodes", [])
        if n.get("id") not in ("START", "END")
    ]

    nodes = spec.get("nodes", [])
    edges = spec.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return False, "Spec must contain lists: nodes, edges.", {}

    # node id uniqueness
    ids = []
    for n in nodes:
        nid = (n or {}).get("id")
        if not nid or not isinstance(nid, str):
            return False, "Every node must have a string id.", {}
        if nid in ("START", "END"):
            return False, "Do not include START/END as normal nodes (edges can reference them).", {}
        ids.append(nid)
    if len(ids) != len(set(ids)):
        return False, "Duplicate node ids found.", {}

    node_set = set(ids) | {"START", "END"}

    # normalize tools + validate node configs
    for n in nodes:
        kind = (n.get("kind") or "process").lower()

        if kind == "agent":
            tools = n.get("tools") or []
            tools = [t for t in tools if t in AVAILABLE_AGENT_TOOLS]  
            n["tools"] = tools
            n["add_data"] = "Yes" if str(n.get("add_data", "No")).lower() in ("yes","1","true") else "No"
            
            if not n.get("system_prompt") and n.get("prompt_template"):
                n["system_prompt"] = n["prompt_template"]


        elif kind == "process" or kind in ["api", "function", "data_transformation"]:
            mode = (n.get("process_mode") or "api").lower()
            if kind!="process":
                kind="process"
                n["kind"]="process"

            n["process_mode"] = mode
            if mode == "api":
                if not (n.get("api_url") or "").strip():
                    return False, f"Process[{n['id']}] mode=api requires api_url.", {}
                n["http_method"] = (n.get("http_method") or "POST").upper()
            elif mode == "function":
                if not (n.get("function_name") or "").strip():
                    return False, f"Process[{n['id']}] mode=function requires function_name.", {}
                # Optional: enforce existence in PROCESS_FUNCTIONS
                if n["function_name"] not in PROCESS_FUNCTIONS:
                    return False, f"Unknown function_name '{n['function_name']}' for node {n['id']}.", {}
            elif mode == "data_transformation":
                n["transform_expr"] = normalize_transform_expr(n.get("transform_expr",""))
                # --- Context-aware fix: if node uploads data, "df" should not discard the upload ---
                expr = (n.get("transform_expr") or "").strip()
                has_upload = bool((n.get("upload_api_url") or "").strip() or (n.get("file_path") or "").strip() or (n.get("path_file") or "").strip())

                if has_upload:
                    # LLM often emits out=df (normalized to df). Treat that as "use uploaded_df".
                    if expr in ("df", "data", "out", "out=df", "out = df",""):
                        n["transform_expr"] = "uploaded_df"  # OR "" if you prefer upload-only behavior


            else:
                return False, f"Invalid process_mode '{mode}' in node {n['id']}.", {}

        elif kind == "condition":
            mode = (n.get("condition_mode") or "route").lower()
            n["condition_mode"] = mode
            
            if not n.get("condition_expr") and n.get("condition_expression"):
                    n["condition_expr"] = n["condition_xpression"]

            expr = n.get("condition_expr")

        else:
            return False, f"Unknown kind '{kind}' in node {n['id']}.", {}

    # validate edges endpoints
    for e in edges:
        src = e.get("source")
        tgt = e.get("target")
        if src not in node_set or tgt not in node_set:
            return False, f"Edge references unknown node: {src} -> {tgt}", {}

    # ensure at least one START outgoing and one END incoming
    if not any(e.get("source") == "START" for e in edges):
        return False, "No edge from START.", {}
    if not any(e.get("target") == "END" for e in edges):
        return False, "No edge to END.", {}

    spec["nodes"] = nodes
    spec["edges"] = edges
    return True, "OK", spec

def spec_to_flow_state(spec: dict) -> StreamlitFlowState:
    nodes_spec = spec.get("nodes", [])
    edges_spec = spec.get("edges", [])

    # layout: left-to-right
    x0, y0 = 50, 150
    dx, dy = 250, 110

    # Build nodes
    nodes = [
        StreamlitFlowNode("START", (x0, y0), {"content": "START", "kind": "system"},
                          node_type="input", source_position="right",
                          connectable=False, deletable=True, selectable=True),
        StreamlitFlowNode("END", (x0 + dx * (len(nodes_spec) + 1), y0), {"content": "END", "kind": "system"},
                          node_type="output", target_position="left",
                          connectable=False, deletable=True, selectable=True)
    ]

    for i, n in enumerate(nodes_spec, start=1):
        nid = n["id"]
        kind = (n.get("kind") or "process").title()
        data = dict(n)

        if data.get("kind") == "condition":
            data["condition_expr"] = n.get("condition_expr", "")
            data["condition_mode"] = n.get("condition_mode", "route")
            data["true_target"] = n.get("true_target")
            data["false_target"] = n.get("false_target")

        data["content"] = f"{kind}: {nid}"
        nodes.append(
            StreamlitFlowNode(
                nid,
                (x0 + dx * i, y0 + dy * ((i-1) % 4)),  # simple wrap every 4 rows
                data,
                node_type="default",
                source_position="right",
                target_position="left",
                connectable=True,
                deletable=True,
                selectable=True,
            )
        )

    # Build edges
    edges = []
    for e in edges_spec:
        src = e["source"]
        tgt = e["target"]
        eid = e.get("id") or f"{src}->{tgt}"
        edges.append(
            StreamlitFlowEdge(
                eid, src, tgt,
                label=e.get("label"),
                edge_type="default",
                animated=bool(e.get("animated", False)),
                deletable=True
            )
        )

    flow_state = StreamlitFlowState(nodes, edges)

    # apply your existing constraints
    ensure_start_end(flow_state)  
    enforce_left_to_right(flow_state)  
    enforce_condition_out_degree(flow_state, max_out=2)  
    enforce_process_out_degree(flow_state, max_out=1)  
    init_condition_targets_from_edge_labels(flow_state)
    sync_condition_edges_with_node_targets(flow_state)
    label_condition_edges(flow_state) 

    return flow_state



# --------------------
# Backend: LangGraph scripts
# --------------------      

# Deployment-friendly file path resolution
def resolve_file_path(file_path: str) -> str:
    """Resolve configured file paths using environment variables, 

    Supported patterns:
      - ENV:KEY  -> os.getenv("KEY"), e.g. ENV:FILE_PATH
      - ${KEY}   -> os.getenv("KEY"), e.g. ${FILE_PATH}
      - plain path -> returned as-is, e.g. 

    This enables deployment users to override workflow file paths via a .env file.
    """

    load_dotenv()
    p = (file_path or "").strip()

    if p.upper().startswith("ENV:"):
        key = p.split(":", 1)[1].strip()
        return os.getenv(key, "")

    if p.startswith("${") and p.endswith("}"):
        key = p[2:-1].strip()
        return os.getenv(key, "")

    return p

# This function is to create python scripts which can be execute the workflow independently
def generate_langgraph_script(flow_state) -> str:
    """
    Generate a standalone Python script that is behaviorally consistent with
    the in-app "Test Workflow" execution (build_graph_from_canvas()).
    """
    import textwrap
    
    # --- Serialize canvas nodes/edges into plain dicts for generated script ---
    nodes = [{"id": n.id, "data": (n.data or {})} for n in (flow_state.nodes or [])]
    edges = [{
        "id": getattr(e, "id", "") or f"{getattr(e,'source','')}->{getattr(e,'target','')}",
        "source": getattr(e, "source", None),
        "target": getattr(e, "target", None),
    } for e in (flow_state.edges or [])]

    # Build the script using triple-quoted strings to eliminate quote issues
    script = f'''import operator
import json
import io
import ast
import html
from urllib import request
from typing import Annotated, TypedDict, Any, Dict, List, Optional
import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
import os

# ------------------------------------------------------------------
# NOTE: You must provide your tool + function registries here.
# The app uses TOOL_REGISTRY and PROCESS_FUNCTIONS; export them similarly.
# ------------------------------------------------------------------
PROCESS_FUNCTIONS = {{}}  # e.g., {{'make_order': make_order_fn}}
TOOL_REGISTRY = {{}}      # e.g., {{'websearch': websearch_tool}}


# =================================================================
# STATE AND HELPER FUNCTIONS
# =================================================================

class WorkflowState(TypedDict, total=False):
    history: Annotated[list, operator.add]
    next_node: str
    data: pd.DataFrame
    fragments: Annotated[dict, operator.or_]
    agent_output: str


def df_to_jsonable(df: pd.DataFrame) -> Any:
    return df.to_dict(orient='records')


def make_state_jsonable(state: dict) -> dict:
    safe = dict(state or {{}})
    data = safe.get('data', None)
    if isinstance(data, pd.DataFrame):
        safe['data'] = df_to_jsonable(data)
        safe['_data_format'] = 'dataframe_records'
    return safe


def coerce_to_dataframe(obj: Any) -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        return pd.DataFrame([obj])
    if isinstance(obj, list):
        try:
            return pd.DataFrame(obj)
        except Exception:
            return pd.DataFrame({{'value': obj}})
    return pd.DataFrame({{'value': [obj]}})


def get_active_df(state: dict) -> pd.DataFrame:
    if state is None:
        return pd.DataFrame()
    data = state.get('data', None)
    if isinstance(data, pd.DataFrame):
        return data
    return coerce_to_dataframe(data)


def get_active_df_for(node_id: str, state: dict) -> pd.DataFrame:
    frags = state.get('fragments')
    if isinstance(frags, dict):
        df = frags.get(node_id)
        if isinstance(df, pd.DataFrame):
            return df
        dfs = [v for v in frags.values() if isinstance(v, pd.DataFrame)]
        if len(dfs) == 1:
            return dfs[0]
    return get_active_df(state)


def parse_api_response_to_df(resp_bytes: bytes, content_type: str = '') -> pd.DataFrame:
    ct = (content_type or '').lower()
    if 'text/csv' in ct or 'application/csv' in ct:
        text = resp_bytes.decode('utf-8', errors='replace')
        return pd.read_csv(io.StringIO(text), keep_default_na=False, na_filter=False)
    text = resp_bytes.decode('utf-8', errors='replace').strip()
    try:
        obj = json.loads(text)
        return coerce_to_dataframe(obj)
    except Exception:
        return pd.read_csv(io.StringIO(text))


def call_api(api_url: str, api_key: str, payload: dict, http_method: str = 'POST') -> dict:
    def _json_default(o):
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient='records')
        return str(o)
    
    http_method = (http_method or 'POST').upper()
    headers = {{
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {{api_key}}' if api_key else ''
    }}
    if http_method in ('POST', 'PUT', 'PATCH'):
        body = json.dumps(payload, default=_json_default).encode('utf-8')
        req = request.Request(api_url, data=body, headers=headers, method=http_method)
    elif http_method == 'GET':
        req = request.Request(api_url, headers=headers, method='GET')
    else:
        raise ValueError(f'Unsupported http_method: {{http_method}}')
    with request.urlopen(req, timeout=30) as resp:
        resp_bytes = resp.read()
        content_type = resp.headers.get('Content-Type', '')
        return {{'_raw_bytes': resp_bytes, '_content_type': content_type}}


def resolve_file_path(file_path: str) -> str:
    load_dotenv()
    p = (file_path or "").strip()
    if p.upper().startswith("ENV:"):
        key = p.split(":", 1)[1].strip()
        return os.getenv(key, "")
    if p.startswith("${{") and p.endswith("}}"):
        key = p[2:-1].strip()
        return os.getenv(key, "")
    return p


# =================================================================
# SAFE CONDITION EVALUATION
# =================================================================

_ALLOWED_BUILTINS = {{'len': len, 'any': any, 'all': all, 'min': min, 'max': max, 'sum': sum}}


class _SafeExprValidator(ast.NodeVisitor):
    _allowed_nodes = (
        ast.Expression, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare,
        ast.Name, ast.Load, ast.Constant, ast.Subscript, ast.Attribute,
        ast.List, ast.Tuple, ast.Dict, ast.Set,
        ast.And, ast.Or, ast.Not,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
        ast.Is, ast.IsNot,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
        ast.Call,
    )
    _allowed_call_names = set(_ALLOWED_BUILTINS.keys())
    
    def generic_visit(self, node):
        if not isinstance(node, self._allowed_nodes):
            raise ValueError(f'Disallowed expression element: {{type(node).__name__}}')
        return super().generic_visit(node)
    
    def visit_Call(self, node: ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in self._allowed_call_names:
            raise ValueError('Only calls to safe builtins are allowed (len/any/all/min/max/sum).')
        self.generic_visit(node)


def safe_eval_condition(expr: str, state: WorkflowState) -> bool:
    expr = (expr or '').strip()
    expr = html.unescape(expr)
    if not expr:
        return True
    tree = ast.parse(expr, mode='eval')
    _SafeExprValidator().visit(tree)
    code = compile(tree, '<condition>', 'eval')
    locals_ = {{
        'state': state,
        'data': state.get('data') if state.get('data') is not None else pd.DataFrame(),
        'df': state.get('data') if state.get('data') is not None else pd.DataFrame(),
        'agent_output': state.get('agent_output') or '',
        'history': state.get('history') or [],
        'fragments': state.get('fragments') or {{}},
        'next_node': state.get('next_node') or '',
    }}
    return bool(eval(code, {{'__builtins__': _ALLOWED_BUILTINS}}, locals_))


# =================================================================
# SAFE DATA TRANSFORMATION (SINGLE-LINE)
# =================================================================

_ALLOWED_TRANSFORM_BUILTINS = {{'len': len, 'min': min, 'max': max, 'sum': sum, 'abs': abs, 'round': round}}


class _SafeTransformValidator(ast.NodeVisitor):
    _allowed_nodes = (
        ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare,
        ast.Name, ast.Load, ast.Constant,
        ast.Subscript, ast.Slice,
        ast.List, ast.Tuple, ast.Dict, ast.Set,
        ast.And, ast.Or, ast.Not,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
        ast.BitAnd, ast.BitOr, ast.Invert,
        ast.Attribute,
        ast.Call,
        ast.IfExp,
        ast.keyword,
        ast.In, ast.NotIn,
    )
    _allowed_df_methods = {{
        'assign', 'rename', 'drop', 'dropna', 'fillna', 'astype',
        'query', 'sort_values', 'sort_index',
        'merge', 'join',
        'groupby', 'agg', 'pivot_table',
        'reset_index', 'set_index',
        'head', 'tail',
        'copy', 'eval',
    }}
    _allowed_pd_funcs = {{'to_datetime', 'to_numeric', 'cut', 'qcut', 'concat'}}
    _allowed_call_names = set(_ALLOWED_TRANSFORM_BUILTINS.keys())
    
    def generic_visit(self, node):
        if not isinstance(node, self._allowed_nodes):
            raise ValueError(f'Disallowed expression element: {{type(node).__name__}}')
        return super().generic_visit(node)
    
    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith('__'):
            raise ValueError('Dunder attribute access is not allowed.')
        self.generic_visit(node)
    
    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id not in self._allowed_call_names:
                raise ValueError(f"Call to '{{node.func.id}}' is not allowed.")
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            base = node.func.value.id
            method = node.func.attr
            if base == 'df':
                if method not in self._allowed_df_methods:
                    raise ValueError(f"df.{{method}}(...) is not allowed.")
            elif base == 'pd':
                if method not in self._allowed_pd_funcs:
                    raise ValueError(f"pd.{{method}}(...) is not allowed.")
            else:
                if method not in self._allowed_df_methods:
                    raise ValueError(f"{{method}}(...) is not allowed.")
        self.generic_visit(node)


def safe_eval_transform(expr: str, state: WorkflowState, node_id: str, uploaded_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    expr = (expr or '').strip()
    if not expr:
        return get_active_df_for(node_id, state)
    expr = html.unescape(expr)
    tree = ast.parse(expr, mode='eval')
    _SafeTransformValidator().visit(tree)
    code = compile(tree, '<data_transformation>', 'eval')
    df0 = get_active_df_for(node_id, state)
    if df0 is None or not isinstance(df0, pd.DataFrame):
        df0 = pd.DataFrame()
    df = df0.copy()
    locals_ = {{
        'df': df, 
        'pd': pd, 
        'state': state, 
        'uploaded_df': uploaded_df,
        'data': df,
        'agent_output': state.get('agent_output') or '',
        'history': state.get('history') or [],
    }}
    result = eval(code, {{'__builtins__': _ALLOWED_TRANSFORM_BUILTINS}}, locals_)
    if result is None:
        return df
    return coerce_to_dataframe(result)


# =================================================================
# SAFE DATA TRANSFORMATION (MULTI-LINE BLOCK)
# =================================================================

class _SafeTransformBlockValidator(ast.NodeVisitor):
    """
    Allow a constrained subset of Python *statements* for multi-line DataFrame transforms.
    Runs with locals: df, pd, state, uploaded_df
    Users should set `out = <df-like>` OR mutate df in-place.
    """
    _allowed_nodes = (
        ast.Module,
        ast.Expr,
        ast.Assign, ast.AnnAssign, ast.AugAssign,
        ast.Name, ast.Load, ast.Store,
        ast.Constant,
        ast.Subscript, ast.Slice,
        ast.List, ast.Tuple, ast.Dict, ast.Set,
        ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp,
        ast.And, ast.Or, ast.Not,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
        ast.If, ast.In, ast.NotIn, ast.BitAnd, ast.BitOr, ast.Invert,
        ast.Attribute,
        ast.Call,
        ast.keyword,
    )
    _allowed_df_methods = _SafeTransformValidator._allowed_df_methods
    _allowed_pd_funcs = _SafeTransformValidator._allowed_pd_funcs
    _allowed_call_names = set(_ALLOWED_TRANSFORM_BUILTINS.keys())
    
    def generic_visit(self, node):
        if not isinstance(node, self._allowed_nodes):
            raise ValueError(f"Disallowed statement element: {{type(node).__name__}}")
        return super().generic_visit(node)
    
    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith("__"):
            raise ValueError("Dunder attribute access is not allowed.")
        self.generic_visit(node)
    
    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id not in self._allowed_call_names:
                raise ValueError(f"Call to '{{node.func.id}}' is not allowed.")
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            base = node.func.value.id
            method = node.func.attr
            if base == 'df':
                if method not in self._allowed_df_methods:
                    raise ValueError(f"df.{{method}}(...) is not allowed.")
            elif base == 'pd':
                if method not in self._allowed_pd_funcs:
                    raise ValueError(f"pd.{{method}}(...) is not allowed.")
            elif base == 'uploaded_df':
                if method not in self._allowed_df_methods:
                    raise ValueError(f"uploaded_df.{{method}}(...) is not allowed.")
            else:
                if method not in self._allowed_df_methods:
                    raise ValueError(f"{{method}}(...) is not allowed.")
        self.generic_visit(node)


def safe_exec_transform(code_str: str, state: WorkflowState, node_id: str, uploaded_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Execute multi-line pandas transformation code.
    Available locals:
      - df: DataFrame copy of active fragment/data
      - pd: pandas
      - state: workflow state
      - uploaded_df: optional DataFrame loaded from file or API
    Output convention:
      - If user sets `out`, use it
      - Else return mutated `df`
    """
    code_str = (code_str or '').strip()
    if not code_str:
        return get_active_df_for(node_id, state)
    code_str = html.unescape(code_str)
    tree = ast.parse(code_str, mode='exec')
    _SafeTransformBlockValidator().visit(tree)
    compiled = compile(tree, '<data_transformation_block>', 'exec')
    df0 = get_active_df_for(node_id, state)
    if df0 is None or not isinstance(df0, pd.DataFrame):
        df0 = pd.DataFrame()
    df = df0.copy()
    locals_ = {{'df': df, 'pd': pd, 'state': state, 'out': None, 'uploaded_df': uploaded_df}}
    exec(compiled, {{'__builtins__': _ALLOWED_TRANSFORM_BUILTINS}}, locals_)
    result = locals_.get('out', None)
    if result is None:
        return df
    return coerce_to_dataframe(result)


# =================================================================
# NODE CREATION FUNCTIONS
# =================================================================

def create_process_node(node_id: str, cfg: dict, successor_id: str | None):
    def node_func(state: WorkflowState):
        mode = (cfg or {{}}).get('process_mode', 'api')
        fragments_mode = bool(state.get('fragments'))
        out_key = 'fragments' if fragments_mode else 'data'
        
        def _wrap(df: pd.DataFrame):
            if out_key == 'fragments':
                target_key = successor_id or node_id
                return {{'history': [f'Process[{{node_id}}] OK'], 'fragments': {{target_key: df, node_id: df}}}}
            return {{'history': [f'Process[{{node_id}}] OK'], 'data': df}}
        
        if mode == 'api':
            api_url = (cfg or {{}}).get('api_url') or ''
            api_key = (cfg or {{}}).get('api_key') or ''
            http_method = ((cfg or {{}}).get('http_method') or 'POST').upper()
            if not api_url:
                return {{'history': [f'Process[{{node_id}}] ERROR: api_url missing']}}
            payload = {{'node_id': node_id, 'state': make_state_jsonable(state)}}
            try:
                api_result = call_api(api_url, api_key, payload, http_method=http_method)
                if isinstance(api_result, dict) and '_raw_bytes' in api_result:
                    df = parse_api_response_to_df(api_result['_raw_bytes'], api_result.get('_content_type', ''))
                    return _wrap(df)
                return _wrap(coerce_to_dataframe(api_result))
            except Exception as e:
                return {{'history': [f'Process[{{node_id}}] API ERROR: {{e}}']}}
        
        elif mode == 'function':
            fn_name = (cfg or {{}}).get('function_name') or ''
            fn = PROCESS_FUNCTIONS.get(fn_name)
            if not fn:
                return {{'history': [f"Process[{{node_id}}] ERROR: unknown function '{{fn_name}}'"]}}
            try:
                result = fn(state, node_id) if fn else None
                if isinstance(result, dict):
                    patch = dict(result)
                    target_key = successor_id or node_id
                    patch.setdefault('fragments', {{}})
                    if 'fragments' in patch and isinstance(patch['fragments'], dict):
                        if node_id in patch['fragments'] and target_key not in patch['fragments']:
                            patch['fragments'][target_key] = patch['fragments'][node_id]
                    return patch
                return _wrap(coerce_to_dataframe(result))
            except Exception as e:
                return {{'history': [f'Process[{{node_id}}] FUNCTION ERROR: {{e}}']}}
        
        elif mode == 'data_transformation':
            raw_path = (cfg or {{}}).get('file_path') or (cfg or {{}}).get('path_file') or ''
            file_path = resolve_file_path(raw_path) if raw_path else ''
            upload_api_url = (cfg or {{}}).get('upload_api_url') or ''
            upload_api_key = (cfg or {{}}).get('upload_api_key') or ''
            expr = (cfg or {{}}).get('transform_expr') or ''
            uploaded_df = None
            
            if file_path:
                uploaded_df = pd.read_csv(file_path, keep_default_na=False, na_filter=False)
                uploaded_df = coerce_to_dataframe(uploaded_df)
            elif upload_api_url:
                api_result = call_api(upload_api_url, upload_api_key, payload={{}}, http_method='GET')
                if isinstance(api_result, dict) and '_raw_bytes' in api_result:
                    uploaded_df = parse_api_response_to_df(api_result['_raw_bytes'], api_result.get('_content_type', ''))
                    uploaded_df = coerce_to_dataframe(uploaded_df)
                else:
                    uploaded_df = coerce_to_dataframe(api_result)
            
            expr2 = (expr or '').strip()
            if uploaded_df is not None and expr2 in ('', 'df', 'data'):
                return _wrap(uploaded_df)
            
            try:
                if ('\\n' in expr2) or (';' in expr2):
                    out_df = safe_exec_transform(expr2, state, node_id, uploaded_df=uploaded_df)
                elif 'out' in expr2:
                    expr2 = expr2 + '\\n'
                    out_df = safe_exec_transform(expr2, state, node_id, uploaded_df=uploaded_df)
                else:
                    out_df = safe_eval_transform(expr2, state, node_id, uploaded_df=uploaded_df)
                return _wrap(out_df)
            except Exception as e:
                return {{'history': [f'Process[{{node_id}}] data_transformation ERROR: {{e}}']}}
        
        return {{'history': [f'Process[{{node_id}}] ERROR: unknown mode {{mode}}']}}
    
    return node_func


def print_stream(agent, user_prompt):
    agent_message = ''
    return_message = ''
    for chunk in agent.stream({{"messages": HumanMessage(content=user_prompt)}}, stream_mode="values"):
        latest_message = chunk["messages"][-1]
        if isinstance(latest_message, HumanMessage):
            agent_message = agent_message + f"You: {{latest_message.content}}"
        elif isinstance(latest_message, AIMessage):
            return_message = return_message + latest_message.content
            agent_message = agent_message + f"agent: {{latest_message.content}}"
            for call in getattr(latest_message, "tool_calls", []) or []:
                tool_id = call.get("id")
                tool_name = call.get("name")
                tool_args = call.get("args")
                agent_message = agent_message + f"Calling tools: id={{tool_id}}, name={{tool_name}}, args={{tool_args}}"
        elif isinstance(latest_message, ToolMessage):
            agent_message = agent_message + f"Tools ({{latest_message.name}}): {{latest_message.content}}"
        agent_message = agent_message + "\\n"
    return return_message


def create_agent_node(node_id: str, system_prompt: str, tools: List[str], add_data: Any, data_rows: int, next_id: str | None):
    def agent_func(state: WorkflowState):
        load_dotenv()
        
        resolved_tools = []
        for t in (tools or []):
            if isinstance(t, str):
                tt = t.strip()
                if tt in TOOL_REGISTRY:
                    resolved_tools.append(TOOL_REGISTRY[tt])
            else:
                resolved_tools.append(t)
        
        api_key = os.getenv('LITELLM_API_KEY')
        api_base = os.getenv('LITELLM_API_BASE')
        model = os.getenv('LITELLM_MODEL')
        llm = ChatOpenAI(model=model, api_key=api_key, base_url=api_base, streaming=True, temperature=0)
        
        prev_agent_output = state.get('agent_output', '') or ''
        data = get_active_df_for(node_id, state)
        fragments_mode = bool(state.get('fragments'))
        out_key = 'fragments' if fragments_mode else 'data'
        
        sample_data = ''
        if isinstance(data, pd.DataFrame) and not data.empty:
            rows = data_rows if data_rows is not None else 10
            sample_data = data.head(rows).to_markdown(index=False)
        
        add_data_flag = 0 if str(add_data).lower() in ('0', 'no', 'false', 'none', '') else 1
        if add_data_flag == 0:
            user_prompt = 'show me your answers'
        else:
            df_context = ''
            if isinstance(data, pd.DataFrame) and not data.empty:
                df_context = f"""
                DATAFRAME SCHEMA: {{list(data.columns)}}
                ROWS: {{len(data)}}
                SAMPLE:
                {{sample_data}}
                """
            user_prompt = f"""Analyze the workflow dataframe and produce the expected output.

            Here is the upstream workflow data you must use:
            {{df_context}}
            """
        
        full_prompt = system_prompt or ''
        if prev_agent_output:
            full_prompt += f"""
            ## Previous Agent Output:
            {{prev_agent_output}}
            """
        
        messages = [SystemMessage(content=full_prompt)]
        try:
            agent = create_agent(model=llm, tools=resolved_tools, system_prompt=full_prompt)
            response = print_stream(agent, user_prompt)
            content = getattr(response, 'content', str(response))
            target_key = next_id or node_id
            if out_key == 'fragments':
                return {{
                    'history': [f'Agent[{{node_id}}] executed'],
                    'agent_output': content,
                    'fragments': {{target_key: data, node_id: data}},
                }}
            return {{
                'history': [f'Agent[{{node_id}}] executed'],
                'agent_output': content,
                'data': data,
            }}
        except Exception as e:
            return {{'history': [f'Agent[{{node_id}}] ERROR: {{e}}']}}
    
    return agent_func


def create_condition_node(node_id: str, condition_expr: str):
    def cond_node(state: WorkflowState):
        fragments_mode = bool(state.get('fragments'))
        out_key = 'fragments' if fragments_mode else 'data'
        df = get_active_df_for(node_id, state)
        if out_key == 'fragments':
            return {{'history': [f'Condition[{{node_id}}] evaluated'], 'fragments': {{node_id: df}}}}
        return {{'history': [f'Condition[{{node_id}}] evaluated'], 'data': df}}
    
    return cond_node


# =================================================================
# GRAPH BUILDER
# =================================================================

FLOW_NODES = {repr(nodes)}
FLOW_EDGES = {repr(edges)}


def _infer_kind(node_data: dict) -> str:
    d = node_data or {{}}
    if d.get('kind') in ('process', 'agent', 'condition'):
        return d['kind']
    content = (d.get('content') or '').lower()
    if content.startswith('process:'): return 'process'
    if content.startswith('agent:'): return 'agent'
    if content.startswith('condition:'): return 'condition'
    return 'process'


def _build_successor_map(flow_edges, condition_ids):
    edges = sorted(flow_edges, key=lambda e: e.get('id', '') or f"{{e.get('source', '')}}-{{e.get('target', '')}}")
    succ = {{}}
    for e in edges:
        src = e.get('source')
        tgt = e.get('target')
        if not src or not tgt:
            continue
        if src in condition_ids:
            continue
        if src in ('START', 'END') or tgt in ('START',):
            continue
        succ[src] = tgt
    return succ


def _pick_condition_targets(node_id: str, edges: list, node_data: dict):
    outgoing = [e for e in edges if e.get('source') == node_id]
    outgoing.sort(key=lambda e: e.get('id', '') or f"{{e.get('source', '')}}-{{e.get('target', '')}}")
    tt = (node_data or {{}}).get('true_target')
    ft = (node_data or {{}}).get('false_target')
    if tt and ft:
        return tt, ft
    targets = [e.get('target') for e in outgoing if e.get('target')]
    if len(targets) >= 2:
        return targets[0], targets[1]
    if len(targets) == 1:
        return targets[0], 'END'
    return 'END', 'END'


def build_graph_from_canvas(flow_nodes, flow_edges):
    builder = StateGraph(WorkflowState)
    condition_ids = {{n['id'] for n in flow_nodes if (n.get('data') or {{}}).get('kind') == 'condition'}}
    successor_by_src = _build_successor_map(flow_edges, condition_ids)
    condition_expr_by_id = {{}}
    condition_mode_by_id = {{}}
    
    # Add nodes
    for n in flow_nodes:
        nid = n['id']
        if nid in ('START', 'END'):
            continue
        data = n.get('data') or {{}}
        kind = (data or {{}}).get('kind') or _infer_kind(data)
        if kind == 'process':
            builder.add_node(nid, create_process_node(nid, data, successor_by_src.get(nid)))
        elif kind == 'agent':
            prompt = data.get('system_prompt', '') or ''
            tools = data.get('tools', []) or []
            add_data = data.get('add_data', '')
            data_rows = data.get('data_rows', 10)
            builder.add_node(nid, create_agent_node(nid, prompt, tools, add_data, data_rows, successor_by_src.get(nid)))
        elif kind == 'condition':
            expr = data.get('condition_expr', '') or ''
            mode = (data.get('condition_mode', 'route') or 'route').lower()
            condition_ids.add(nid)
            condition_expr_by_id[nid] = expr
            condition_mode_by_id[nid] = mode
            builder.add_node(nid, create_condition_node(nid, expr))
        else:
            builder.add_node(nid, create_process_node(nid, data, successor_by_src.get(nid)))
    
    # Add non-conditional edges
    for e in flow_edges:
        src = e.get('source')
        tgt = e.get('target')
        if not src or not tgt:
            continue
        if src in condition_ids:
            continue
        src_node = START if src == 'START' else src
        tgt_node = END if tgt == 'END' else tgt
        builder.add_edge(src_node, tgt_node)
    
    # Add conditional edges
    for cid in condition_ids:
        node = next((x for x in flow_nodes if x['id'] == cid), None)
        nd = (node.get('data') or {{}}) if node else {{}}
        true_tgt, false_tgt = _pick_condition_targets(cid, flow_edges, nd)
        expr = condition_expr_by_id.get(cid, '')
        mode = (condition_mode_by_id.get(cid) or 'route').lower()
        
        def _make_router(expr: str):
            def _route(state: WorkflowState):
                try:
                    return 'true' if safe_eval_condition(expr, state) else 'false'
                except Exception as e:
                    hist = state.get('history') or []
                    hist = hist + [f'Condition eval ERROR: {{e}} expr={{expr!r}}']
                    state['history'] = hist
                    return 'false'
            return _route
        
        if mode in ('split', 'split_send', 'split_send_api', 'send', 'fanout'):
            def _make_split_router(expr: str, true_target: str, false_target: str, _cid=cid):
                def _route(state: WorkflowState):
                    df = get_active_df_for(_cid, state)
                    df_true = df
                    df_false = df.iloc[0:0].copy()
                    try:
                        expr2 = (expr or '').strip()
                        if expr2:
                            tree = ast.parse(expr2, mode='eval')
                            _SafeExprValidator().visit(tree)
                            code = compile(tree, '<condition_split>', 'eval')
                            locals_ = {{
                                'state': state,
                                'df': df,
                                'data': df,
                                'agent_output': state.get('agent_output') or '',
                                'history': state.get('history') or [],
                                'next_node': state.get('next_node') or '',
                            }}
                            val = eval(code, {{'__builtins__': _ALLOWED_BUILTINS}}, locals_)
                            import numpy as np
                            if isinstance(val, (bool, int)) and not hasattr(val, 'shape'):
                                if bool(val):
                                    df_true, df_false = df, df.iloc[0:0].copy()
                                else:
                                    df_true, df_false = df.iloc[0:0].copy(), df
                            elif hasattr(val, 'dtype') or isinstance(val, (list, tuple, np.ndarray)):
                                mask = val
                                if hasattr(mask, 'to_numpy'):
                                    mask = mask.to_numpy()
                                mask = np.asarray(mask).astype(bool)
                                if mask.shape[0] != len(df):
                                    raise ValueError(f'mask length {{mask.shape[0]}} != df length {{len(df)}}')
                                df_true = df.loc[mask].copy()
                                df_false = df.loc[~mask].copy()
                            elif isinstance(val, pd.DataFrame):
                                df_true = val
                                df_false = df.drop(df_true.index, errors='ignore').copy()
                            else:
                                if bool(val):
                                    df_true, df_false = df, df.iloc[0:0].copy()
                                else:
                                    df_true, df_false = df.iloc[0:0].copy(), df
                    except Exception as e:
                        hist = state.get('history') or []
                        hist = hist + [f'Condition split ERROR: {{e}} expr={{expr!r}}']
                        state['history'] = hist
                        df_true, df_false = df.iloc[0:0].copy(), df
                    t = END if true_target == 'END' else true_target
                    f = END if false_target == 'END' else false_target
                    return [
                        Send(t, {{'history': [f'Condition[{{_cid}}] split -> TRUE rows={{len(df_true)}}'], 'fragments': {{t: df_true, _cid: df_true}}}}),
                        Send(f, {{'history': [f'Condition[{{_cid}}] split -> FALSE rows={{len(df_false)}}'], 'fragments': {{f: df_false, _cid: df_false}}}}),
                    ]
                return _route
            builder.add_conditional_edges(cid, _make_split_router(expr, true_tgt, false_tgt))
        else:
            builder.add_conditional_edges(
                cid,
                _make_router(expr),
                {{
                    'true': END if true_tgt == 'END' else true_tgt,
                    'false': END if false_tgt == 'END' else false_tgt,
                }},
            )
    
    return builder.compile()


graph = build_graph_from_canvas(FLOW_NODES, FLOW_EDGES)


if __name__ == '__main__':
    initial_state: WorkflowState = {{
        'history': [],
        'data': pd.DataFrame(),
        'next_node': '',
        'agent_output': '',
        'fragments': {{}},
    }}
    result = graph.invoke(initial_state)
    print('=== Final History ===')
    print(result.get('history', []))
    print('=== Final Agent Output ===')
    print(result.get('agent_output', ''))
    print('=== Final Data ===')
    d = result.get('data')
    if isinstance(d, pd.DataFrame):
        print(d.head(20).to_string(index=False))
    else:
        print(d)
    print('=== Final Fragments Keys ===')
    fr = result.get('fragments') or {{}}
    print(list(fr.keys()) if isinstance(fr, dict) else fr)
'''
    
    return script



####################
##Front end UI and functions
####################

# --------------------
# apply workflow constraints
# --------------------
def ensure_start_end(flow_state):
    ids = {n.id for n in flow_state.nodes}
    if "START" not in ids:
        flow_state.nodes.append(
            StreamlitFlowNode(
                "START", (50, 150), {"content": "START", "kind": "system"},
                node_type="input",
                source_position="right", 
                #target_position=None,
                connectable=False, deletable=True, selectable=True
            )
        )
    if "END" not in ids:
        flow_state.nodes.append(
            StreamlitFlowNode(
                "END", (700, 150), {"content": "END", "kind": "system"},
                node_type="output",
                #source_position=None, 
                target_position="left",
                connectable=False, deletable=True, selectable=True
            )
        )


def enforce_left_to_right(flow_state):
    if False:
        node_x = {n.id: n.position["x"] for n in flow_state.nodes}
        cleaned = []
        for e in flow_state.edges:
            sx = node_x.get(e.source, None)
            tx = node_x.get(e.target, None)
            # keep only edges whose nodes still exist and are L->R
            if sx is None or tx is None:
                continue
            if sx < tx:
                cleaned.append(e)
        flow_state.edges = cleaned


# --------------------
# code/graph dialog 
# --------------------
@st.dialog("Workflow Code & Graph", width="large", dismissible=False)
def show_code_dialog(graph):
    
    #st.code(st.session_state.get("last_script","<no script yet>"), language="python")
    #st.code(st.session_state.get("last_mermaid","<no mermaid yet>"), language="text")

    st.markdown("### Generated LangGraph Python Script")
    st.code(
        generate_langgraph_script(st.session_state.flow_state),
        language="python"
    )

    st.markdown("---")
    st.markdown("### LangGraph Mermaid Diagram")

    mermaid_code = graph.get_graph().draw_mermaid()


    components.html(
        f"""
        <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
        <script>
        mermaid.initialize({{ startOnLoad: true, theme: "default" }});
        </script>

        <div class="mermaid">
        {mermaid_code}
        </div>
        """,
        height=500,
        scrolling=True,
    )

    
    st.download_button(
        "Download Python Script",
        generate_langgraph_script(st.session_state.flow_state),
        file_name="workflow_langgraph.py"
    )

    
    # Close button: clear flag and rerun to remove dialog
    if st.button("Close"):
        st.session_state.show_code_open = False
        st.rerun()


# --------------------
# edit node dialog 
# --------------------
@st.dialog("Edit Node", width="medium", dismissible=False)
def edit_node_dialog():
    node_id = st.session_state.edit_node_id
    if not node_id:
        return

    # find the node object
    node = next(
        (n for n in st.session_state.flow_state.nodes if n.id == node_id),
        None
    )
    if not node:
        return

    original_data = node.data or {}
    data = copy.deepcopy(original_data)


    st.markdown(f"### Node: `{node.id}`")

    # ---- Node type ----
    kind = data.get("kind", "process")
    
    if kind=="process":
        index_kind=0
    elif kind=="agent":
        index_kind=1
    elif kind=="condition":
        index_kind=2

    kind = st.selectbox(
        "Node type",
        ["process", "agent", "condition"],
        index=index_kind
    )


    data["kind"] = kind
    data["content"] = f"{kind.title()}: {node.id}"

    st.divider()

    # ---- Process node ----
    if kind == "process":
        # Mode selector

        mode = (data.get("process_mode") or "api").strip().lower()

        mode_options = ["api", "function", "data_transformation"]  # keep in sync with radio options

        # safe default even if mode is unknown (e.g., "upload")
        mode_index = mode_options.index(mode) if mode in mode_options else 0

        mode = st.radio(
            "Process execution mode",
            mode_options,
            index=mode_index,
            horizontal=True
        )
        data["process_mode"] = mode


        if mode == "api":
            
            data["http_method"] = st.selectbox(
                "HTTP method",
                options=["POST"],
                index=0,
                disabled=True
            )

            data["api_url"] = st.text_input(
                "API endpoint URL",
                value=data.get("api_url", "") or "",
                placeholder="https://api.company.com/run_job"
            )
            data["api_key"] = st.text_input(
                "API key",
                value=data.get("api_key", "") or "",
                type="password",
                help="Stored in session state/canvas node data. Consider using secrets manager for production."
            )
            # clear function/upload field
            data["function_name"] = None
            data["file_path"]=None
            data["transform_expr"]=None
            data["upload_api_url"]=None
            data["upload_api_key"]=None

        elif mode == "function":  
            # Available functions from registry
            fn_names = sorted(PROCESS_FUNCTIONS.keys())

            if not fn_names:
                st.warning("No process functions registered.")
                data["function_name"] = None
            else:
                current_fn = data.get("function_name")
                if current_fn not in fn_names:
                    current_fn = fn_names[0]
                
                def get_fn_help(name):
                    fn = PROCESS_FUNCTIONS.get(name)
                    return fn.__doc__ if fn and fn.__doc__ else ""
                
                data["function_name"] = st.selectbox(
                    "Function name",
                    options=fn_names,
                    index=fn_names.index(current_fn),
                    help=get_fn_help(current_fn)
                )

            # clear api/upload fields
            data["api_url"] = None
            data["api_key"] = None
            data["file_path"]=None
            data["transform_expr"]=None

        elif mode == "upload" and False:
            data["file_path"] = st.text_input(
                "CSV file path",
                value=data.get("file_path", "") or "",
            )

            # clear api/function fields
            data["api_url"] = None
            data["api_key"] = None
            data["function_name"] = None
            data["transform_expr"]=None

        elif mode == "data_transformation":
            st.markdown("#### Upload data: ")
            data["file_path"] = st.text_input(
                "CSV file path (optional)",
                value=data.get("file_path", "") or "",
                help="Optional. If provided, CSV will be loaded into uploaded_df."
            )
            
            data["upload_api_url"] = st.text_input(
                "API GET URL (optional)",
                value=data.get("upload_api_url", "") or "",
                help="Optional. Used when CSV file path is empty. Response may be CSV or JSON; it will be parsed into uploaded_df."
            )
            data["upload_api_key"] = st.text_input(
                "API key for GET (optional)",
                value=data.get("upload_api_key", "") or "",
                type="password",
                help="Optional. If your GET endpoint requires Bearer auth."
            )

            st.divider()
            st.markdown("#### Transformation expression (python): ")
            data["transform_expr"] = st.text_area(
                "Python code to transform DataFrame (df)",
                value=data.get("transform_expr", "") or "",
                height=140,
                help=(
                    "Write a Python code using df (pandas DataFrame) on state['data'] or state['fragments'], using uploaded_df for new uploaded data. "
                    "Return a DataFrame. Expression examples:\n"
                    "- df.assign(total=df['a']+df['b'])\n"
                    "- df.query('demand > inv')\n"
                    "- df.eval('proj = inv + supply - demand')\n"
                    "- df.dropna().reset_index(drop=True)\n\n"
                    "Multi-line examples with return of 'out':\n"
                    "- tmp = df.groupby('sku', as_index=False).agg({'qty':'sum'})\n\n"
                    "  tmp['pct'] = tmp['qty'] / tmp['qty'].sum()\n\n"
                    "  out= tmp.sort_values('qty', ascending=False)\n\n"
                    "If transform code is empty and upload is provided, this node performs upload only.\n\n"
                    "Example for concat/merge new uploaded data:\n"
                    "- df.merge(uploaded_df, on='id', how='left')\n"
                    "- pd.concat([df, uploaded_df.query('demand>0')], ignore_index=True)\n\n"
                    "or multi-lines, with return of 'out' \n\n"
                    "- uploaded_df=uploaded_df.query('demand>0')\n\n "
                    "  out=pd.concat([df,uploaded_df])\n"
                )
            )
            
            expr_val = data["transform_expr"]
            # session state store for validation + preview
            if "transform_validation" not in st.session_state:
                st.session_state.transform_validation = {}
            if node.id not in st.session_state.transform_validation:
                st.session_state.transform_validation[node.id] = {
                    "ok": True,
                    "message": "",
                    "preview": None,   # markdown/string preview
                }

            colE1, colE2 = st.columns([1, 2])
            with colE1:
                if st.button("Evaluate", use_container_width=True):
                    
                    if not expr_val.strip():
                            st.session_state.transform_validation[node.id] = {
                                "ok": True,
                                "message": "Empty transformation (no-op).",
                                "preview": None,
                            }
                    else:
                        expr2 = (expr_val or "").strip()
                        ok, msg = validate_transform_expr(expr2)
                        preview_txt = None

                        if ok:
                            try:
                                # Evaluate against current workflow state
                                # Use the current runtime state (not the 'data' dict), same as other node edits.
                                
                                eval_state = st.session_state.get("last_result") or {"data": pd.DataFrame(), "history": [], "next_node": "", "agent_output": "", "fragments":{}}

                                # Ensure we have a df consistent with runtime semantics
                                df_for_preview = get_active_df_for(node_id, eval_state)
                                if df_for_preview is None or not isinstance(df_for_preview, pd.DataFrame):
                                    df_for_preview = pd.DataFrame()

                                if False: #check column name in the str
                                    field_trace = st.session_state.get("last_field_trace", "") or ""
                                    # Extract column names from the string (handles "Index: ..." and extra spaces)
                                    cols = []
                                    if field_trace:
                                        # common pattern: you appended df.head(1).to_string(...) into field_trace
                                        # so take the first non-empty line that looks like a header row
                                        lines = [ln.strip() for ln in field_trace.splitlines() if ln.strip()]
                                        if lines:
                                            # heuristic: pandas to_string header line usually starts with column names
                                            # take first line, split by whitespace
                                            cols = [c for c in lines[0].split() if c and c != "Index:"]

                                else: #instead of using str, use column directly
                                    cols = st.session_state.get("last_preview_columns", []) or []
                                # If columns found, ensure preview df has them
                                if cols:
                                    for c in cols:
                                        if c not in df_for_preview.columns:
                                            df_for_preview[c] = pd.Series(dtype="object")


                                # Put it back so safe_eval_transform sees what runtime would see
                                eval_state = dict(eval_state)
                                eval_state["data"] = df_for_preview

                                if ("\n" in expr2) or (";" in expr2):
                                    out_df = safe_exec_transform(expr2, eval_state, node_id)  # multi-line
                                else:
                                    out_df = safe_eval_transform(expr2, eval_state, node_id)  # single-line

                                preview_txt = coerce_to_dataframe(out_df).head(10).to_markdown(index=False)

                                
                                msg = "Evaluation OK. Preview below."
                            except Exception as e:
                                
                                msg = str(e)
                                if "not defined" in msg or "UndefinedVariableError" in msg:
                                    msg += " (Preview uses the last Test Workflow state. Run Test Workflow with data that includes this column, or ensure the upstream node produces it.)"
                                    ok = True                                
                                ok = False

                        st.session_state.transform_validation[node.id] = {
                            "ok": ok,
                            "message": msg,
                            "preview": preview_txt,
                        }

            with colE2:
                v = st.session_state.transform_validation.get(node.id, {"ok": True, "message": "", "preview": None})
                if v["message"]:
                    if v["ok"]:
                        st.success(v["message"])
                    else:
                        st.error(v["message"])
                else:
                    st.caption("Click Evaluate to validate syntax/allowed operations and preview output.")

            # Show preview (if present)
            v = st.session_state.transform_validation.get(node.id, {"preview": None})
            
            if v.get("preview"):
                st.markdown("**Preview (first 10 rows)**")
                st.code(v["preview"], language="markdown")

            # clear other mode-specific fields
            data["api_url"] = None
            data["api_key"] = None
            data["function_name"] = None



    # ---- Agent node ----
    elif kind=="agent":
        data["system_prompt"] = st.text_area(
            "System prompt",
            value=data.get("system_prompt", "") or "",
            height=120
        )
        data["add_data"] = st.radio(
            "Add workflow state data into system prompt",
            ["No", "Yes"],
            index=0 if (data.get("add_data","No") == "No") else 1,
            horizontal=True
        )


        selected_tools = data.get("tools", []) or []

        selected_tools = st.multiselect(
            "Tools available to this agent",
            options=AVAILABLE_AGENT_TOOLS,
            default=[t for t in selected_tools if t in AVAILABLE_AGENT_TOOLS],
            help="Select one or more tools this agent is allowed to call"
        )

        data["tools"] = selected_tools

        # clear irrelevant fields
        data["process_spec"] = None


    # ---- Condition node ----
    elif kind == "condition":
        
        data["condition_mode"] = st.radio(
            "Condition behavior",
            ["route", "split"],
            index=0 if (data.get("condition_mode", "route") in ("route", "routing")) else 1,
            horizontal=True,
            help="route: choose one branch based on expression (bool). split: fan-out to BOTH branches, sending row-filtered fragment to each via LangGraph Send API."
        )
        
        data["condition_expr"] = st.text_area(
            "Condition expression (Python)",
            value=data.get("condition_expr", "") or "",
            height=80,
            help="Evaluated safely with names: state, data, agent_output, history, next_node. If true -> True branch, else -> False branch."
        )
        expr_val=data["condition_expr"]

        # --- Validation session state store ---
        if "cond_validation" not in st.session_state:
            st.session_state.cond_validation = {}
        if node.id not in st.session_state.cond_validation:
            st.session_state.cond_validation[node.id] = {"ok": True, "message": ""}

        
        colT1, colT2 = st.columns([1, 2])
        with colT1:
            if st.button("Evaluate", use_container_width=True):
                if not expr_val.strip():
                    st.session_state.cond_validation[node.id] = {
                        "ok": True,
                        "message": "Empty condition (always True)."
                    }
                else:
                    ok, msg = validate_condition_expr(expr_val)
                    st.session_state.cond_validation[node.id] = {"ok": ok, "message": msg}

        with colT2:
            v = st.session_state.cond_validation.get(node.id, {"ok": True, "message": ""})
            if v["message"]:
                if v["ok"]:
                    st.success(v["message"])
                else:
                    st.error(v["message"])
            else:
                st.caption("Click Evaluate to validate syntax and safe operations.")
    

        outgoing = [e for e in st.session_state.flow_state.edges if getattr(e, 'source', None) == node.id]
        outgoing_targets = [getattr(e, 'target', None) for e in outgoing if getattr(e, 'target', None)]
        if outgoing_targets:
            options = list(dict.fromkeys(outgoing_targets))
            true_default = data.get('true_target') if data.get('true_target') in options else options[0]
            false_default = data.get('false_target') if data.get('false_target') in options else (options[1] if len(options) > 1 else options[0])
            data['true_target'] = st.selectbox('True branch goes to', options=options, index=options.index(true_default))
            data['false_target'] = st.selectbox('False branch goes to', options=options, index=options.index(false_default))
        else:
            st.info('Connect this condition node to two downstream nodes. The first two outbound edges will be used as True/False by default.')


    st.divider()

    # ---- Actions ----
    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Cancel", use_container_width=True):
            # discard draft, do NOT touch node.data
            st.session_state.edit_node_id = None
            st.rerun()

    with col2:
        
        disable_save = False
        if data.get("kind") == "condition":
            # Validate on the fly (cheap) OR rely on last Evaluate result
            ok, msg = validate_condition_expr(data.get("condition_expr", ""))
            # Keep message in session state for visibility
            if "cond_validation" not in st.session_state:
                st.session_state.cond_validation = {}
            st.session_state.cond_validation[node.id] = {"ok": ok, "message": msg}
            disable_save = not ok

        if data.get("kind") == "process" and data.get("process_mode") == "data_transformation":
            ok, msg = validate_transform_expr(data.get("transform_expr", ""))
            if "transform_validation" not in st.session_state:
                st.session_state.transform_validation = {}
            st.session_state.transform_validation[node.id] = {
                "ok": ok,
                "message": msg,
                "preview": st.session_state.transform_validation.get(node.id, {}).get("preview")
            }
            disable_save = not ok

        if st.button("Save & Close", use_container_width=True, disabled=disable_save):
            
            if disable_save:
                st.error("Cannot save: expression has errors. Click Evaluate to see details.")
            else:
                st.session_state.edit_node_id = None
                # write back
                node.data = data
                st.rerun()


@st.dialog("Workflow Manager", width="medium", dismissible=False)
def workflow_manager_dialog():
    st.markdown("### Manage Workflows")

    # ---- Workflow name ----
    wf_name = st.text_input(
        "Workflow name",
        value=st.session_state.get("workflow_name", ""),
        placeholder="my_workflow"
    )
    st.session_state.workflow_name = wf_name

    # ---- Save ----
    disabled = len(st.session_state.flow_state.nodes) <= 2
    if st.button("Save Workflow", use_container_width=True, disabled=disabled):
        ensure_start_end(st.session_state.flow_state)
        enforce_left_to_right(st.session_state.flow_state)
        enforce_condition_out_degree(st.session_state.flow_state, max_out=2)
        enforce_process_out_degree(st.session_state.flow_state, max_out=1)
        sync_condition_edges_with_node_targets(st.session_state.flow_state)
        label_condition_edges(st.session_state.flow_state)

        path = save_workflow_to_file(
            st.session_state.flow_state,
            wf_name or "workflow"
        )
        st.success(f"Saved to {path}")

    st.divider()

    # ---- Open ----
    saved = list_saved_workflows()
    if saved:
        selected = st.selectbox("Open saved workflow", options=saved)
        if st.button("Load Selected", use_container_width=True):
            st.session_state.flow_state = load_workflow_from_file(selected)
            ensure_start_end(st.session_state.flow_state)
            enforce_left_to_right(st.session_state.flow_state)
            enforce_condition_out_degree(st.session_state.flow_state, max_out=2)
            enforce_process_out_degree(st.session_state.flow_state, max_out=1)
            sync_condition_edges_with_node_targets(st.session_state.flow_state)
            label_condition_edges(st.session_state.flow_state)

            st.success(f"Loaded {selected}")
            st.session_state.show_workflow_manager = False
            st.rerun()
    else:
        st.caption("No saved workflows yet.")


    # ---- New / Clear ----
    if st.button("New (Clear Workflow)", use_container_width=True):
        st.session_state.flow_state = StreamlitFlowState(
            [
                StreamlitFlowNode(
                    "START", (50, 150), {"content": "START", "kind": "system"},
                    node_type="input", source_position="right"
                ),
                StreamlitFlowNode(
                    "END", (700, 150), {"content": "END", "kind": "system"},
                    node_type="output", target_position="left"
                ),
            ],
            []
        )
        st.session_state.show_workflow_manager = False
        st.rerun()

    if st.button("Close", use_container_width=True):
        st.session_state.show_workflow_manager = False
        st.rerun()


# --------------------
# UI set up
# --------------------
st.set_page_config(layout="wide")
st.markdown("#### Workflow Agent Builder")

# Initialize Flow State
if "flow_state" not in st.session_state:

    nodes = [
        StreamlitFlowNode(
            "START", (50, 150), {"content": "START", "kind": "system"},
            node_type="input",
            source_position="right", 
            #target_position=None,
            connectable=False, deletable=True, selectable=True
        ),
        StreamlitFlowNode(
            "END", (700, 150), {"content": "END", "kind": "system"},
            node_type="output",
            #source_position=None, 
            target_position="left",
            connectable=False, deletable=True, selectable=True
        ),
    ]

    st.session_state.flow_state = StreamlitFlowState(nodes, [])

col_canvas, col_config = st.columns([3, 1])

# --------------------
# Config UI at right 
# --------------------
with col_config:

    #st.subheader("Node Editor")
    if False:
        # --- Save / Open workflow ---
        wf_name = st.text_input(
            'Workflow name',
            value=st.session_state.get('workflow_name',''),
            placeholder='my_workflow'
        )
        st.session_state.workflow_name = wf_name

        colS1, colS2 = st.columns([1,1])

        with colS1:
            if st.button('Save Workflow', use_container_width=True):
                ensure_start_end(st.session_state.flow_state)
                enforce_left_to_right(st.session_state.flow_state)
                enforce_condition_out_degree(st.session_state.flow_state, max_out=2)
                enforce_process_out_degree(st.session_state.flow_state, max_out=1)
                sync_condition_edges_with_node_targets(st.session_state.flow_state)
                label_condition_edges(st.session_state.flow_state)
                path = save_workflow_to_file(st.session_state.flow_state, wf_name or 'workflow')
                st.success(f'Saved to {path}')

        with colS2:
            if st.button('New (Clear)', use_container_width=True):
                st.session_state.flow_state = StreamlitFlowState([
                    StreamlitFlowNode('START', (50,150), {'content':'START'}, 'input', source_position='right', ),
                    StreamlitFlowNode('END', (700,150), {'content':'END'}, 'output', target_position='left', ),
                ], [])
                st.rerun()

        saved = list_saved_workflows()
        if saved:
            selected_wf = st.selectbox('Open saved workflow', options=saved, index=0)
            if st.button('Load Selected', use_container_width=True):
                st.session_state.flow_state = load_workflow_from_file(selected_wf)
                ensure_start_end(st.session_state.flow_state)
                enforce_left_to_right(st.session_state.flow_state)
                enforce_condition_out_degree(st.session_state.flow_state, max_out=2)
                enforce_process_out_degree(st.session_state.flow_state, max_out=1)
                sync_condition_edges_with_node_targets(st.session_state.flow_state)
                label_condition_edges(st.session_state.flow_state)
                st.success(f'Loaded {selected_wf}')
                st.rerun()
        else:
            st.caption('No saved workflows yet.')

    #workflow generator from prompt
    st.markdown("###### Generate Workflow from Prompt")

    wf_prompt = st.text_area(
        "Describe the workflow",
        value=st.session_state.get("wf_prompt_text",""),
        height=140,
        placeholder="Example: add a process to upload data from C:\\Users\\sample_data.csv, and filter the data for demand>990..."
    )
    st.session_state.wf_prompt_text = wf_prompt

    
    wf_image = st.file_uploader(
        "Optional: upload an image describing the process (png/jpg/webp)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False
    )

    mode = st.radio("Apply mode", ["Replace canvas", "Append to canvas"], horizontal=True, index=0)
    
    if mode == "Append to canvas":
        st.info("Nodes added to canvas. Connect them manually to existing workflow.")

    if st.button("Generate Workflow", use_container_width=True):
        try:
            
            img_bytes = None
            img_mime = None
            if wf_image is not None:
                img_bytes = wf_image.read()
                img_mime = wf_image.type  # e.g., "image/png"
                
                st.session_state["wf_prompt_image_bytes"] = wf_image.getvalue()
                st.session_state["wf_prompt_image_mime"] = wf_image.type


            spec = llm_generate_workflow_spec(wf_prompt, image_bytes=img_bytes, image_mime=img_mime)

            ok, msg, spec2 = validate_and_normalize_spec(spec)
            if not ok:
                st.error(msg)

            else:
                new_state = spec_to_flow_state(spec2)

                if mode == "Replace canvas":
                    st.session_state.flow_state = new_state
                else:
                    # append nodes (simple merge)
                    existing_ids = {n.id for n in st.session_state.flow_state.nodes}
                    
                    st.session_state.flow_state.nodes += [
                            n for n in new_state.nodes
                            if n.id not in existing_ids and n.id not in ("START", "END")
                        ]

                st.success("Workflow generated on canvas.")
                st.rerun()
        except Exception as e:
            st.error(f"Generation failed: {e}")

    st.markdown("###### Add nodes to Workflow")
    #generate workflow from manual drag/drop
    new_node_id = st.text_input("Node Name")

    node_type = st.selectbox("Type", ["Process", "Agent", "Condition"])
    
    if st.button("Add Node to Canvas"):

        #kind = "process" if node_type == "Process" else "agent"
        kind = (
            "process" if node_type == "Process" else
            "agent" if node_type == "Agent" else
            "condition"
        )

        new_node = StreamlitFlowNode(
            new_node_id,
            (350, 150),
            {
                "content": f"{node_type}: {new_node_id}",
                "kind": kind,
                
                "process_mode": "api" if kind == "process" else None,
                "api_url": "" if kind == "process" else None,
                "api_key": "" if kind == "process" else None,
                "function_name": "" if kind == "process" else None,
                "transform_expr": "" if kind == "process" else None,
                "file_path": "" if kind == "process" else None,
                "upload_api_url": "" if kind == "process" else None,
                "upload_api_key": "" if kind == "process" else None,
                "system_prompt": "" if kind == "agent" else None,
                "tools": [] if kind == "agent" else None,
            },
            node_type="default",
            source_position="right",
            target_position="left",
            connectable=True,
            deletable=True,
            selectable=True,
        )
        st.session_state.flow_state.nodes.append(new_node)
        st.rerun()


    st.divider()

    if "show_workflow_manager" not in st.session_state:
        st.session_state.show_workflow_manager = False

    if st.button("Workflow Manager", use_container_width=True):
        st.session_state.show_workflow_manager = True

    if st.session_state.show_workflow_manager:
        workflow_manager_dialog()

    if st.button("Test Workflow", use_container_width=True):
        
        ensure_start_end(st.session_state.flow_state)
        enforce_left_to_right(st.session_state.flow_state)
        enforce_condition_out_degree(st.session_state.flow_state, max_out=2)
        enforce_process_out_degree(st.session_state.flow_state, max_out=1)
        sync_condition_edges_with_node_targets(st.session_state.flow_state)
        label_condition_edges(st.session_state.flow_state)

        # Validate workflow is not empty
        workflow_nodes = [n for n in st.session_state.flow_state.nodes if n.id not in ("START", "END")]
        start_edges = [e for e in st.session_state.flow_state.edges if e.source == "START"]
        
        can_execute = True
        
        if not workflow_nodes:
            st.error("Workflow is empty. Add at least one node before testing.")
            can_execute = False
        elif not start_edges:
            st.error("No workflow entry point. Add an edge from START to a node.")
            can_execute = False
        else:
            ok, errors = validate_expressions_on_canvas(st.session_state.flow_state)
            if not ok:
                st.error("Fix these expression errors before testing:")
                for e in errors:
                    st.write(f"- {e}")
                can_execute = False

        if can_execute:
            graph = build_graph_from_canvas(st.session_state.flow_state.nodes,
                                        st.session_state.flow_state.edges)

            st.session_state.last_script = generate_langgraph_script(st.session_state.flow_state)
            st.session_state.last_mermaid = graph.get_graph().draw_mermaid()

            initial_state = {"history": [], "data": pd.DataFrame(), "next_node": "", "agent_output": "", "fragments":{}}

            # Capture per-node execution snapshots
            trace = []
            field_trace=""
            if False: 
                # stream_mode='values' rely on the last history, not good for split mode
                for step_state in graph.stream(initial_state, stream_mode="values"):
                    trace.append({
                        "history": list(step_state.get("history", [])),
                        "data": step_state.get("data", pd.DataFrame()),
                        "fragments": dict(step_state.get("fragments", {})),
                        "next_node": step_state.get("next_node", ""),
                        "agent_output": step_state.get("agent_output", ""),
                    })

            else: 
                for upd in graph.stream(initial_state, stream_mode="updates"):
                    for node_id, patch in upd.items():
                        patch=patch or {}
                        trace.append({
                            "node_id": node_id,
                            "patch": patch,
                            # optional convenience fields
                            "history": list(patch.get("history", [])),
                            "data": patch.get("data", None),
                            "fragments": dict(patch.get("fragments", {}) or {}),
                            "agent_output": patch.get("agent_output", ""),
                        })

                            
                        df_for_trace = None

                        # 1) Prefer fragments
                        frags = patch.get("fragments") or {}
                        if isinstance(frags, dict) and frags:
                            # try exact node_id first
                            cand = frags.get(node_id)
                            if hasattr(cand, "head"):
                                df_for_trace = cand
                            else:
                                # otherwise take the first DataFrame-like fragment
                                for v in frags.values():
                                    if hasattr(v, "head"):
                                        df_for_trace = v
                                        break

                        # 2) Fallback to data
                        if df_for_trace is None:
                            d = patch.get("data", None)
                            if hasattr(d, "head"):
                                df_for_trace = d

                        # 3) Append preview safely
                        if df_for_trace is not None:
                            field_trace += (
                                df_for_trace.head(1).to_string(index=False) + "\n"
                            )

            
            if df_for_trace is not None and isinstance(df_for_trace, pd.DataFrame):
                st.session_state.last_preview_columns = list(df_for_trace.columns)

            st.session_state.last_field_trace = field_trace
            st.session_state.last_trace = trace
            final_state = trace[-1] if trace else initial_state
            st.session_state.last_result = final_state   # optional convenience



    if st.button("Clear Execution Trace", use_container_width=True):
        st.session_state.last_trace = []
        st.session_state.last_result = None
        st.rerun()


    if "show_code_open" not in st.session_state:
        st.session_state.show_code_open = False
    
    if "edit_node_id" not in st.session_state:
        st.session_state.edit_node_id = None
        
    if st.button("Show Code & Graph", use_container_width=True):
        st.session_state.show_code_open = True
        
    
    if st.session_state.show_code_open:
        # Validate workflow before building graph
        workflow_nodes = [n for n in st.session_state.flow_state.nodes if n.id not in ("START", "END")]
        start_edges = [e for e in st.session_state.flow_state.edges if e.source == "START"]
        
        if not workflow_nodes:
            st.error("Workflow is empty. Add at least one node before viewing code & graph.")
            if st.button("Close", key="close_empty_workflow"):
                st.session_state.show_code_open = False
                st.rerun()
        elif not start_edges:
            st.error("No workflow entry point. Add an edge from START to a node.")
            if st.button("Close", key="close_no_start"):
                st.session_state.show_code_open = False
                st.rerun()
        else:
            graph = build_graph_from_canvas(st.session_state.flow_state.nodes,
                                        st.session_state.flow_state.edges)
            show_code_dialog(graph)


 

# --------------------
# workflow canvas UI   
# --------------------
with col_canvas:
    # The Interactive Canvas
    st.session_state.flow_state = streamlit_flow(
        "langgraph_flow",
        st.session_state.flow_state,
        height=700,
        show_controls=True,
        enable_node_menu=True,
        enable_edge_menu=True,
        get_edge_on_click=True, 
        get_node_on_click=True,
        allow_new_edges=True,
       
    )
    
    ensure_start_end(st.session_state.flow_state)
    enforce_left_to_right(st.session_state.flow_state)
    enforce_condition_out_degree(st.session_state.flow_state, max_out=2)
    enforce_process_out_degree(st.session_state.flow_state, max_out=1)
    sync_condition_edges_with_node_targets(st.session_state.flow_state)
    label_condition_edges(st.session_state.flow_state)

    selected_id = getattr(st.session_state.flow_state, "selected_id", None)
    
    node_ids = {n.id for n in st.session_state.flow_state.nodes}

    if selected_id in node_ids and selected_id not in ["START", "END"]:
        st.session_state.edit_node_id = selected_id

    if st.session_state.edit_node_id:
        edit_node_dialog()


    st.info("**Tips:** Right-click nodes/edges to delete. Drag ports to connect. Scroll to zoom.")


# --------------------
# trace UI at bottom for testing
# --------------------

def _infer_node_from_history(history: List[Any]) -> Optional[str]:
    """Infer node id from last history entry like 'Process[nodeA] ...' or 'Agent[nodeB] executed'."""
    _NODE_RE = re.compile(r"^(Process|Agent|Condition)\[(.*?)\]")
    if not history:
        return None
    last = history[-1]
    if not isinstance(last, str):
        return None
    m = _NODE_RE.match(last.strip())
    if not m:
        return None
    return m.group(2)

def render_execution_trace(trace: List[Dict[str, Any]]):
    """Full-width section showing state['history'] and state['data'] after each node execution."""
    st.subheader("Execution Trace (per node)")

    if not trace:
        st.info("No trace captured.")
        return

    st.caption(f"Captured {len(trace)} state snapshots (one per node execution step).")

    for i, state in enumerate(trace, start=1):
        history = state.get("history", [])
        
        data = state.get("data", pd.DataFrame())
        agent_output = state.get("agent_output", "")

        #if i==0:
            #node_id="initialization"
        #else:
            #node_id = _infer_node_from_history(history)
        
        node_id = state.get("node_id", "unknown")
        

        with st.expander(f"Step {i}: {node_id}", expanded=(i == len(trace))):
            patch = state.get("patch", {}) or {}
            colA, colB, colC, colD = st.columns(4)
            with colA:
                st.markdown("**state['history']**")
                history = patch.get('history', []) if patch is not None else []
                st.code(history, language="python")
            with colB:
                st.markdown("**state['data']**")
                data=patch.get("data")
                if data is None:
                    data=pd.DataFrame()
                if isinstance(data, pd.DataFrame):
                    row_count = len(data)
                    col_count = len(data.columns)
                    st.caption(f"rows: {row_count} | columns: {col_count}")
                    st.dataframe(data.head(10), width="stretch")
                else:
                    df=coerce_to_dataframe(data)
                    row_count = len(df)
                    col_count = len(df.columns)
                    st.caption(f"rows: {row_count} | columns: {col_count}")
                    st.dataframe(df.head(10), width="stretch")
            with colC:
                st.markdown("**state['agent_output']**")
                agent_output = patch.get("agent_output", "") or ""
                st.markdown(agent_output)
            with colD:
                st.markdown("**state['fragments']**")
                #frags = state.get("fragments") or {}
                frags = patch.get("fragments", {}) or {}

                current_node = state.get("node_id")

                if isinstance(frags, dict) and frags:
                    if current_node in frags:
                        df = frags[current_node]
                        row_count = len(df)
                        st.caption(f"current fragment: {current_node} | rows:{row_count}")
                        v = frags[current_node]
                        st.dataframe(v.head(10), width="stretch")
                    else:
                        st.caption("No fragment for current node")




st.divider()

if "last_trace" in st.session_state and st.session_state.last_trace:
    trace_data = st.session_state.get('last_trace') or {}
    render_execution_trace(trace_data)
else:
    st.caption("Run **Test Workflow** to see per-node execution results here.")
