
from mcp.server.fastmcp import FastMCP
import requests
from io import StringIO
import csv
import sys

mcp = FastMCP("SupplyChain_tools")

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

def load_data_from_api(url: str) :
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        csv_text = response.text

        # Parse CSV into rows
        f = StringIO(csv_text)
        reader = csv.DictReader(f)
        rows = list(reader)

        # Return JSON
        return {
            "columns": reader.fieldnames,
            "rows": rows,
            "row_count": len(rows)
        }

    except Exception as e:
        return  str(e)
    
@mcp.tool()
def get_event():
    """
    This tool is "get_event". 
    Call this tool to get all the disruption event data which may impact supply chain. It includes:
     - event location (loc), 
     - event description (Event_Desc), 
     - event type (Event_type), 
     - event level (Event_Level), 
     - event date (Event_Date). 
    """

    api_str="https://docs.google.com/spreadsheets/d/e/2PACX-1vRE-L21cOrGtbiAV9kVzoQ2v_qlEEQU-Bnf68ueFVFYwT4wNEV40D2aKWEMo_U1kYDL32ecsKBv_VIE/pub?output=csv"
    response=load_data_from_api(api_str)
    
    return response

if __name__ == "__main__":
    # IMPORTANT: in stdio transport, avoid printing to stdout.
    # If you need logs, write to stderr:
    print("Starting MCP stdio server...", file=sys.stderr)
    mcp.run(transport="stdio")   # mcp.run() is also stdio by default
