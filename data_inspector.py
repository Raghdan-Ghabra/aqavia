from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
import pandas as pd

def inspect_dataset(df: pd.DataFrame, focus_column: str = None, rounding_digits: int = 2):

    console = Console()

    df = df.round({col: rounding_digits for col in df.select_dtypes(include='number').columns})

    # Basic info panel
    console.print(Panel(f"[bold green]Dataset Loaded Successfully![/bold green]\nShape: {df.shape[0]} rows, {df.shape[1]} columns"))

    # Styling
    table = Table(title="Dataset Columns", title_style="bold blue")
    table.add_column("Index", style="dim")
    table.add_column("Column Name", style="cyan")

    for i, col in enumerate(df.columns, 1):
        table.add_row(str(i), col)

    console.print(table)
    console.print("\n[bold blue]First 3 Rows (Key Information):[/bold blue]")

    key_columns = [
        'DIM_TIME',
        'GEO_NAME_SHORT',
        'DIM_SEX',
        'DIM_AGE',
        'RATE_PER_1000_N'
    ]


    sample_table = Table(title="Sample Data (First 3 Rows)", title_style="bold blue")


    for col in key_columns:
        if col == focus_column:
            sample_table.add_column(col, style="yellow bold")
        else:
            sample_table.add_column(col, style="cyan")
    for _, row in df.head(3).iterrows():
        row_values = []
        for col in key_columns:
            if col in df.columns:
                row_values.append(str(row[col]))
            else:
                row_values.append("N/A")
        sample_table.add_row(*row_values)

    console.print(sample_table)



    # checking missing
    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing == 0:
        console.print("\n[bold green]✅ No missing values found![/bold green]")
    else:
        console.print("\n[bold red]❌ Missing values detected:[/bold red]")
        missing_table = Table(title="Missing Values Per Column", title_style="bold red")
        missing_table.add_column("Column", style="dim")
        missing_table.add_column("Count", style="red")
        for col, count in missing[missing > 0].items():
            missing_table.add_row(col, str(count))
        console.print(missing_table)

    # checking for dupes
    duplicates = df.duplicated().sum()
    if duplicates == 0:
        console.print(f"\n[bold green]✅ No duplicate rows found![/bold green]")
    else:
        console.print(f"\n[bold red]❌ Found {duplicates} duplicate rows![/bold red]")

    # data types table
    types_table = Table(title="Data Types", title_style="bold magenta")
    types_table.add_column("Column", style="dim")
    types_table.add_column("Data Type", style="magenta")

    for col, dtype in df.dtypes.items():
        types_table.add_row(col, str(dtype))
    console.print(types_table)


    # summary of a specific column
    if focus_column and focus_column in df.columns:
        col_data = df[focus_column]
        console.print(f"\n[bold blue]{focus_column} Summary Statistics:[/bold blue]")
        summary_text = Text()
        summary_text.append(f"Min: {col_data.min():.2f} ", style="green")
        summary_text.append(f"Max: {col_data.max():.2f} ", style="red")
        summary_text.append(f"Mean: {col_data.mean():.2f}", style="blue")
        console.print(summary_text)

        # range check
        if col_data.min() >= 0 and col_data.max() <= 1000:
            console.print(f"[bold green]✅ '{focus_column}' values are within expected range [0, 1000].[/bold green]")
        else:
            console.print(f"[bold red]❌ '{focus_column}' has potential outliers![/bold red]")
