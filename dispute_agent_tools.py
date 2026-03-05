
from langchain_core.tools import tool
from io import StringIO
import requests
import pandas as pd
from rich.markdown import Markdown
from rich.console import Console
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, ToolMessage, SystemMessage

###---------------
#Change the File path for the data uploaded for tools
###---------------
FILE_PATH='C:\\Users\\zsui\\OneDrive - WiseTech Global Pty Ltd\\Sync\\ProductManagement\\Research\\dispute'

@tool
def get_deal_id_master():
    """
    This tool is "get_deal_id_master". 
    Call this tool to get deal information for the incentive in PPI including Deal ID, Goal ID and Min cap 
    """

    file_path=f"{FILE_PATH}\\Tool_deal id master.xlsx"
    response=pd.read_excel(file_path, sheet_name='Sheet1').to_markdown()    
    
    return response

@tool
def get_PPI_knowledge_base():
    """
    This tool is to get the knowledge base for PPI as the context to the agent to solve problems. 
    """
    file_path=Path(f"{FILE_PATH}\\PPI_knowledge_base.txt")
    
    md_text = file_path.read_text()

    #md = Markdown(md_text)

    return md_text

#@tool
def get_contract():
    """
    This tool is to get the contract information to the agent to solve problems. 
    """
    file_path=Path(f"{FILE_PATH}\\Contract.txt")
    
    md_text = file_path.read_text(encoding="utf-8")

    #md = Markdown(md_text)

    return md_text

@tool
def get_TXN():
    """
    This tool is "get_TXN". 
    Call this tool to get transcations information for the incentive in PPI including
    - transaction ID
    - reported quantity
    - selling price
    - SKU 
    - Sold amount
    - Deal ID 
    - End customer
    - End customer vertical
    - End customer type
    - Partner Tier 
    """

    file_path=f"{FILE_PATH}\\TXN DB.xlsx"
    response=pd.read_excel(file_path, sheet_name='Sheet1').to_markdown()    
    
    return response

@tool
def get_goals():
    """
    This tool is "get_goals". 
    Call this tool to get goals information for the incentive in PPI including
    - Goal ID
    - Partner ID
    - Qualification criteria
    - Compensation criteria
    """

    file_path=Path(f"{FILE_PATH}\\goals_in_PPI.txt")
    md_text = file_path.read_text()

    #md = Markdown(md_text) 
    
    return md_text

@tool
def get_credits():
    """
    This tool is "get_credits". 
    Call this tool to get credit information for the incentive in PPI including
    - Credit
    - Partner
    - Goal
    """

    file_path=Path(f"{FILE_PATH}\\credits_in_PPI.txt")
    md_text = file_path.read_text()

    #md = Markdown(md_text) 
    
    return md_text


if __name__=="__main__":
    console = Console()
    console.print(get_contract())





