import pandas as pd
import matplotlib.pyplot as plt
import io
import json
from typing import Optional
from langchain_core.tools import tool

# Global state to hold the active DataFrame across tool calls
DATA_STORE = {"df": None}

def set_dataframe(df: pd.DataFrame):
    """Sets the global DataFrame state from Streamlit upload."""
    DATA_STORE["df"] = df.copy()

@tool
def get_dataset_info(query: str = "") -> str:
    """Returns basic metadata, total row count, column names, and missing value counts for the loaded financial dataset."""
    df = DATA_STORE.get("df")
    if df is None:
        return "Error: No CSV file uploaded or loaded into memory."
    try:
        info_dict = {
            "total_rows": int(len(df)),
            "columns": list(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "sample_head": df.head(3).to_dict(orient="records")
        }
        return json.dumps(info_dict, indent=2, default=str)
    except Exception as e:
        return f"Error analyzing dataset info: {str(e)}"

@tool
def categorize_transactions(category_col: str = "Category") -> str:
    """Calculates total spend and transaction count grouped by transaction category."""
    df = DATA_STORE.get("df")
    if df is None:
        return "Error: No CSV file loaded."
    try:
        if category_col not in df.columns:
            # Fallback search for category column
            possible_cols = [c for c in df.columns if "cat" in c.lower() or "type" in c.lower()]
            if possible_cols:
                category_col = possible_cols[0]
            else:
                return f"Error: Category column '{category_col}' not found in dataset columns: {list(df.columns)}"
        
        amount_col = _get_amount_column(df)
        if not amount_col:
            return "Error: Could not automatically detect an Amount/Expense column."

        summary = df.groupby(category_col)[amount_col].agg(['sum', 'count', 'mean']).reset_index()
        summary.columns = [category_col, 'Total_Amount', 'Transaction_Count', 'Average_Amount']
        return summary.to_json(orient="records", indent=2)
    except Exception as e:
        return f"Error categorizing transactions: {str(e)}"

@tool
def get_monthly_summary(date_col: str = "Date") -> str:
    """Provides monthly breakdown of total income, total expenses, net balance, and transaction velocity."""
    df = DATA_STORE.get("df")
    if df is None:
        return "Error: No CSV file loaded."
    try:
        found_date_col = _get_date_column(df, date_col)
        if not found_date_col:
            return "Error: Could not find a valid date column in the dataset."

        amount_col = _get_amount_column(df)
        if not amount_col:
            return "Error: Could not detect an Amount column."

        temp_df = df.copy()
        temp_df['Parsed_Date'] = pd.to_datetime(temp_df[found_date_col], errors='coerce')
        temp_df = temp_df.dropna(subset=['Parsed_Date'])
        temp_df['Year_Month'] = temp_df['Parsed_Date'].dt.to_period('M').astype(str)

        monthly = temp_df.groupby('Year_Month')[amount_col].agg(
            Total_Spend='sum',
            Average_Transaction='mean',
            Transaction_Count='count'
        ).reset_index()

        return monthly.to_json(orient="records", indent=2)
    except Exception as e:
        return f"Error generating monthly summary: {str(e)}"

@tool
def get_category_analysis(category_name: str) -> str:
    """Deep-dives into a specific spending category to list top expenses, average cost, and transaction frequency."""
    df = DATA_STORE.get("df")
    if df is None:
        return "Error: No CSV file loaded."
    try:
        cat_col = None
        for col in df.columns:
            if "cat" in col.lower() or "type" in col.lower():
                cat_col = col
                break
        if not cat_col:
            cat_col = df.columns[0]

        filtered = df[df[cat_col].astype(str).str.contains(category_name, case=False, na=False)]
        if filtered.empty:
            return f"No transactions found matching category: '{category_name}'"

        amount_col = _get_amount_column(df)
        top_expenses = filtered.sort_values(by=amount_col, ascending=False).head(5)

        res = {
            "category": category_name,
            "total_spent": float(filtered[amount_col].sum()),
            "count": int(len(filtered)),
            "average_spend": float(filtered[amount_col].mean()),
            "top_5_largest_transactions": top_expenses.to_dict(orient="records")
        }
        return json.dumps(res, indent=2, default=str)
    except Exception as e:
        return f"Error analyzing category '{category_name}': {str(e)}"

@tool
def check_budget_alerts(monthly_budget_limit: float) -> str:
    """Compares current monthly spending totals against a specified overall monthly budget threshold and issues warnings."""
    df = DATA_STORE.get("df")
    if df is None:
        return "Error: No CSV file loaded."
    try:
        date_col = _get_date_column(df)
        amount_col = _get_amount_column(df)
        
        if not amount_col:
            return "Error: Could not detect Amount column."

        temp_df = df.copy()
        if date_col:
            temp_df['Parsed_Date'] = pd.to_datetime(temp_df[date_col], errors='coerce')
            temp_df['Year_Month'] = temp_df['Parsed_Date'].dt.to_period('M').astype(str)
            monthly_spends = temp_df.groupby('Year_Month')[amount_col].sum().to_dict()
        else:
            monthly_spends = {"Total Dataset Period": float(temp_df[amount_col].sum())}

        alerts = []
        for period, spend in monthly_spends.items():
            status = "EXCEEDED" if spend > monthly_budget_limit else "WITHIN_BUDGET"
            variance = spend - monthly_budget_limit
            alerts.append({
                "period": period,
                "total_spend": spend,
                "budget_limit": monthly_budget_limit,
                "status": status,
                "variance": variance
            })
        return json.dumps(alerts, indent=2)
    except Exception as e:
        return f"Error checking budget alerts: {str(e)}"

@tool
def export_summary_report(dummy: str = "") -> str:
    """Generates an executive text summary report of total key performance indicators for export."""
    df = DATA_STORE.get("df")
    if df is None:
        return "Error: No dataset available for export."
    try:
        amount_col = _get_amount_column(df)
        total_records = len(df)
        total_spend = df[amount_col].sum() if amount_col else "N/A"
        avg_spend = df[amount_col].mean() if amount_col else "N/A"

        report = f"""==================================================
           PERSONAL FINANCE EXECUTIVE SUMMARY            
==================================================
Total Transactions Processed: {total_records}
Total Spending Volume: ${total_spend:,.2f} if isinstance(total_spend, (int, float)) else total_spend
Average Transaction Size: ${avg_spend:,.2f} if isinstance(avg_spend, (int, float)) else avg_spend
=================================================="""
        return report
    except Exception as e:
        return f"Error generating executive report: {str(e)}"

# Helper utility functions inside tools.py
def _get_amount_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if any(term in col.lower() for term in ['amount', 'price', 'cost', 'spend', 'value']):
            return col
    # Fallback to numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns
    return numeric_cols[0] if len(numeric_cols) > 0 else None

def _get_date_column(df: pd.DataFrame, default_col: str = "Date") -> Optional[str]:
    if default_col in df.columns:
        return default_col
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            return col
    return None

ALL_TOOLS = [
    get_dataset_info,
    categorize_transactions,
    get_monthly_summary,
    get_category_analysis,
    check_budget_alerts,
    export_summary_report
]