
import operator
from typing import Annotated, TypedDict
import pandas as pd
import io
import workflow_agent as wa



def register_process_fn(name):
    def deco(fn):
        wa.PROCESS_FUNCTIONS[name] = fn
        return fn
    return deco


@register_process_fn("make_order")
def make_order(state: wa.WorkflowState, node_id: str):
    "make an order"
    df=wa.get_active_df_for(node_id,state)
    df["supply"]=df["supply"]*10

    return {"history": ["function make_order called"], "fragments":df}

@register_process_fn("do_nothing")
def do_nothing(state: wa.WorkflowState, node_id: str):
    "do nothing"
    return {"history": ["function do_nothing called"]}

@register_process_fn("run_promotion")
def run_promotion(state: wa.WorkflowState, node_id: str):
    "run promotion"
    return {"history": ["function run_promotion called"]}
