This is a fork of the original dataprep repo. dpi stands for dataprep improved.  It's simply upgraded to support newer versions of python.

<div align="center"><img width="100%" src="https://github.com/sfu-db/dataprep/raw/develop/assets/logo.png"/></div>

---

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/pypi/l/dataprep?style=flat-square"/></a>
  <a href="https://sfu-db.github.io/dataprep/"><img src="https://img.shields.io/badge/dynamic/json?color=blue&label=docs&prefix=v&query=%24.info.version&url=https%3A%2F%2Fpypi.org%2Fpypi%2Fdataprep%2Fjson&style=flat-square"/></a>
  <a href="https://pypi.org/project/dataprep/"><img src="https://img.shields.io/pypi/pyversions/dataprep?style=flat-square"/></a>
</p>

<p align="center">
  <a href="https://sfu-db.github.io/dataprep/">Documentation</a>
  |
  <a href="https://github.com/sfu-db/dataprep/discussions">Forum</a>
</p>

<p align="center"><b>Low-code data preparation with modern Pandas and Dask support</b></p>

This fork focuses on keeping DataPrep usable for high-quality EDA reports on modern Python data stacks, especially `dataprep.eda.create_report()` and related plotting functions for static and interactive HTML reports. Dask-native execution remains a core requirement for large datasets.

Currently, you can use DataPrep to:

- Collect data from common data sources through [`dataprep.connector`](#connector)
- Do exploratory data analysis through [`dataprep.eda`](#eda)
- Clean and standardize data through [`dataprep.clean`](#clean)
- Generate SQL column-level lineage graphs through [`dataprep.lineage`](#lineage)

## Modernization Targets

| Component | Supported / Target Range | Notes |
| --- | --- | --- |
| Python | 3.10, 3.11, 3.12, 3.13 | Python 3.8 and 3.9 are no longer targeted |
| Pandas | `>=2.2,<3.0` | Pandas 2.x compatibility is a primary goal |
| Dask | `>=2024.7.0` | Dask DataFrame support is a hard requirement |
| NumPy | `>=1.26` | NumPy 2.x compatibility is targeted where dependencies allow |
| Bokeh | `>=3.4,<4.0` | Report interactivity depends on Bokeh 3 compatibility |
| Jinja2 | `>=3.1` | Used for HTML templating |
| SciPy | `>=1.13` | Used by EDA computations |

## Releases

<div align="center">
  <table>
    <tr>
      <th>Repo</th>
      <th>Version</th>
      <th>Downloads</th>
    </tr>
    <tr>
      <td>PyPI</td>
      <td><a href="https://pypi.org/project/dataprep/"><img src="https://img.shields.io/pypi/v/dataprep?style=flat-square"/></a></td>
      <td><a href="https://pepy.tech/project/dataprep"><img src="https://pepy.tech/badge/dataprep"/></a></td>
    </tr>
    <tr>
      <td>conda-forge</td>
      <td><a href="https://anaconda.org/conda-forge/dataprep"><img src="https://img.shields.io/conda/vn/conda-forge/dataprep.svg"/></a></td>
      <td><a href="https://anaconda.org/conda-forge/dataprep"><img src="https://img.shields.io/conda/dn/conda-forge/dataprep.svg"/></a></td>
    </tr>
  </table>
</div>

## Installation

Install the published package:

```bash
pip install -U dataprep
```

Install with optional PyArrow support for modern Pandas string and Arrow-backed workflows:

```bash
pip install -U "dataprep[arrow]"
```

Install from a local checkout of this fork:

```bash
pip install -e ".[arrow]"
```

For development with uv:

```bash
uv sync --extra arrow --group dev
```

## EDA

DataPrep.EDA is a fast and easy EDA (Exploratory Data Analysis) tool in Python. It allows you to understand a Pandas or Dask DataFrame with a few lines of code and produce static or interactive HTML reports.

### Create Profile Reports, Fast

You can create a profile report from a Pandas or Dask DataFrame with the `create_report` function. DataPrep.EDA has the following advantages compared to other tools:

- **[10X Faster](https://arxiv.org/abs/2104.00841)**: DataPrep.EDA can be 10X faster than Pandas-based profiling tools due to its highly optimized Dask-based computing module.
- **Interactive Visualization**: DataPrep.EDA generates interactive visualizations in a report, which makes the report more useful for users and agents.
- **Big Data Support**: DataPrep.EDA supports large datasets by accepting a Dask DataFrame as input and building optimized Dask computations.

The following code demonstrates how to use DataPrep.EDA to create a profile report for the Titanic dataset.

```python
from dataprep.datasets import load_dataset
from dataprep.eda import create_report

df = load_dataset("titanic")
report = create_report(df)

report.show_browser()
report.save("titanic_dataprep_report.html")
```

Click [here](https://docs.dataprep.ai/_downloads/1a61c6aebb3ecbe9dc9742bd6ca78ddb/titanic_dp.html) to see the generated report of the original example.

Click [here](https://docs.dataprep.ai/dev/bench/index.html) to see the benchmark result.

### Dask-Native Reporting

For large datasets, pass a Dask DataFrame directly to DataPrep.EDA. Avoid calling `.compute()` on the full dataset before creating the report.

```python
import dask.dataframe as dd
from dataprep.eda import create_report

# If you use a Dask cluster, create the distributed client in your application first.
# from distributed import Client
# client = Client("tcp://scheduler:8786")

ddf = dd.read_parquet("data/events/")
report = create_report(ddf)

report.save("events_dataprep_report.html")
```

Recommendations for large datasets:

- Prefer columnar formats such as Parquet.
- Use partition sizes that match your cluster and workload, often in the 128 MiB to 512 MiB range.
- Pass Dask DataFrames directly into EDA functions.
- Keep the number of high-cardinality text columns manageable during exploratory iterations.
- Generate and store HTML reports as versioned artifacts so users and agents can inspect the same output.

### Agent-Friendly HTML Reports

DataPrep reports are useful as durable HTML artifacts in data science platforms. For agent workflows:

- Save the report to a stable path with dataset, version, and timestamp metadata in the filename.
- Store the report next to the dataset profile or experiment metadata.
- Prefer deterministic report generation for regression testing and reproducible agent review.
- Keep JavaScript enabled in the browser or agent rendering environment so Bokeh-based interactivity works.
- For future structured consumption, consider pairing the HTML report with a JSON summary export while keeping the public EDA API stable.

### Try DataPrep.EDA Online

Try the original DataPrep.EDA demo in Colab: [DataPrep.EDA Demo in Colab](https://colab.research.google.com/drive/1U_-pAMcne3hK1HbMB3kuEt-093Np_7Uk?usp=sharing)

### Innovative System Design

DataPrep.EDA is a task-centric EDA system in Python. It is carefully designed to improve usability.

- **Task-Centric API Design**: You can declaratively specify a wide range of EDA tasks in different granularities with a single function call. Needed visualizations are generated automatically and intelligently.
- **Auto-Insights**: DataPrep.EDA automatically detects and highlights insights, such as columns with many outliers, to facilitate pattern discovery.
- **How-to Guide**: A how-to guide is provided to show the configuration of each plot function. With this feature, you can customize generated visualizations.

### Learn DataPrep.EDA in 2 Minutes

<a href="https://youtu.be/nSkQy3ew3EI"><img src="assets/eda_video_cover.png"/></a>

Click [here](https://sfu-db.github.io/dataprep/user_guide/eda/introduction.html) to check all the supported tasks.

Check [plot](https://sfu-db.github.io/dataprep/user_guide/eda/plot.html), [plot_correlation](https://sfu-db.github.io/dataprep/user_guide/eda/plot_correlation.html), [plot_missing](https://sfu-db.github.io/dataprep/user_guide/eda/plot_missing.html), and [create_report](https://sfu-db.github.io/dataprep/user_guide/eda/create_report.html) to see how each function works.

## Clean

DataPrep.Clean contains about **140+** functions designed for cleaning and validating data in a DataFrame. It provides:

- **A Convenient GUI**: incorporated into Jupyter Notebook, users can clean their own DataFrame without any coding.
- **A Unified API**: each function follows the syntax `clean_{type}(df, 'column name')`.
- **Speed**: computations are parallelized using Dask. It can clean **50K rows per second** on a dual-core laptop.
- **Transparency**: a report is generated that summarizes the alterations to the data that occurred during cleaning.

The following video shows how to use the DataPrep.Clean GUI:

<a href="https://youtu.be/WtJaVBIVoxQ"><img src="assets/clean_video_cover.png"/></a>

The following example shows how to clean and standardize a column of country names.

```python
from dataprep.clean import clean_country
import pandas as pd

df = pd.DataFrame({"country": ["USA", "country: Canada", "233", " tr ", "NA"]})
df2 = clean_country(df, "country")
df2
```

```text
           country  country_clean
0              USA  United States
1  country: Canada         Canada
2              233        Estonia
3              tr          Turkey
4               NA            NaN
```

Type validation is also supported:

```python
from dataprep.clean import validate_country

series = validate_country(df["country"])
series
```

```text
0     True
1    False
2     True
3     True
4    False
Name: country, dtype: bool
```

Check [Documentation of DataPrep.Clean](https://docs.dataprep.ai/user_guide/clean/introduction.html) to see how each function works.

## Connector

Connector supports loading data from both web APIs and databases.

### Web API

Connector is an intuitive, open-source API wrapper that speeds up development by standardizing calls to multiple APIs as a simple workflow.

Connector provides a simple wrapper to collect structured data from different web APIs, such as Twitter and Spotify, making web data collection easy and efficient without requiring advanced programming skills.

Do you want to leverage the growing number of websites that expose data through public APIs? Connector is for you.

Connector offers several benefits:

- **A Unified API**: You can fetch data using one or two lines of code from [many popular websites](https://github.com/sfu-db/DataConnectorConfigs).
- **Auto Pagination**: Connector automatically handles pagination for APIs that return large result sets. Specify the desired number of returned results with `_count`.
- **Speed**: Through the `_concurrency` argument, Connector can issue API requests in parallel while respecting the API's rate limit policy.

#### How to fetch all publications of Andrew Y. Ng

```python
from dataprep.connector import connect

conn_dblp = connect("dblp", _concurrency=5)
df = await conn_dblp.query("publication", author="Andrew Y. Ng", _count=2000)
```

Detailed examples are available [here](https://github.com/sfu-db/dataprep/tree/develop/examples).

Connector is designed to be easy to extend. If you want to connect with your own web API, you can write a simple [configuration file](https://github.com/sfu-db/DataConnectorConfigs/blob/develop/CONTRIBUTING.md#add-configuration-files). This configuration file describes the API's main attributes, such as URL, query parameters, authorization method, and pagination properties.

### Database

Connector uses [connectorx](https://github.com/sfu-db/connector-x) to enable loading data from databases such as Postgres, MySQL, and SQL Server into Python DataFrames, including pandas, Dask, Modin, Arrow, and Polars. See the [ConnectorX benchmark](https://github.com/sfu-db/connector-x/blob/main/Benchmark.md#benchmark-result-on-aws-r54xlarge).

Install `connectorx` and run one line of code:

```bash
pip install -U connectorx
```

```python
from dataprep.connector import read_sql

read_sql("postgresql://username:password@server:port/database", "SELECT * FROM lineitem")
```

Check [here](https://github.com/sfu-db/connector-x#supported-sources--destinations) for supported databases, DataFrames, and more example usages.

## Lineage

DataPrep.Lineage creates a column-level lineage graph for SQL. This tool is intended to help you create an interactive webpage to explore column-level lineage.

### The Lineage Module Offers

A general introduction of the project can be found in this [blog post](https://medium.com/@shz1/lineagex-the-python-library-for-your-lineage-needs-5e51b77a0032).

- **Automatic Dependency Creation**: When there are dependencies among SQL files, and those tables are not yet in the database, the lineage module automatically tries to find the dependency table and create it.
- **Clean, Simple, Interactive User Interface**: The user interface is simple to use with minimal clutter while showing necessary information.
- **Variety of SQL Statements**: The lineage module supports a variety of SQL statements. Besides the typical `SELECT` statement, it also supports `CREATE TABLE/VIEW [IF NOT EXISTS]`, `INSERT`, and `DELETE` statements.
- **[dbt](https://docs.getdbt.com/) Support**: The lineage module is also implemented in [dbt-LineageX](https://github.com/sfu-db/dbt-lineagex). It can be added into a dbt project and, by using the dbt library [fal](https://github.com/fal-ai/fal), reuse the Python core to create similar output from the dbt project.

### Uses and Demo

The interactive graph looks like this:

<img src="https://raw.githubusercontent.com/sfu-db/lineagex/main/docs/example.gif"/>

Here is a [live demo](https://zshandy.github.io/lineagex-demo/) with the [mimic-iv concepts_postgres](https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/concepts_postgres) files and [navigation instructions](https://sfu-db.github.io/lineagex/output.html#how-to-navigate-the-webpage). It is created with one line of code:

```python
from dataprep.lineage import lineagex

lineagex(
    sql="path/to/sql",
    target_schema="schema1",
    conn_string="postgresql://username:password@server:port/database",
    search_path_schema="schema1, public",
)
```

Check out more detailed usage and examples [here](https://sfu-db.github.io/lineagex/intro.html).

## Documentation

The following documentation can give you an impression of what DataPrep can do:

- [Connector](https://docs.dataprep.ai/user_guide/connector/introduction.html)
- [EDA](https://docs.dataprep.ai/user_guide/eda/introduction.html)
- [Clean](https://docs.dataprep.ai/user_guide/clean/introduction.html)
- [Lineage](https://sfu-db.github.io/lineagex/intro.html)

## Contribute

There are many ways to contribute to DataPrep.

- Submit bugs and help verify fixes.
- Review source code changes.
- Improve Pandas 2.x compatibility.
- Improve Bokeh 3 report rendering.
- Add Dask DataFrame tests, especially for large synthetic datasets.
- Add HTML report smoke tests and regression tests.
- Engage with other DataPrep users and developers on Stack Overflow.
- Ask questions and propose new ideas in our [Forum].
- [![Twitter]](https://twitter.com/dataprepai)
- Contribute bug fixes.
- Provide use cases and write down your user experience.

Please take a look at our [wiki] for development documentation.

[build status]: https://img.shields.io/circleci/build/github/sfu-db/dataprep/master?style=flat-square&token=f68e38757f5c98771f46d1c7e700f285a0b9784d
[forum]: https://github.com/sfu-db/dataprep/discussions
[wiki]: https://github.com/sfu-db/dataprep/wiki
[examples]: https://github.com/sfu-db/dataprep/tree/master/examples
[twitter]: https://img.shields.io/twitter/follow/dataprepai?style=social

## Acknowledgement

Some functionalities of DataPrep are inspired by the following packages.

- [Pandas Profiling](https://github.com/pandas-profiling/pandas-profiling)

  Inspired the report functionality and insights provided in `dataprep.eda`.

- [missingno](https://github.com/ResidentMario/missingno)

  Inspired the missing value analysis in `dataprep.eda`.

## Citing DataPrep

If you use DataPrep, please consider citing the following paper:

Jinglin Peng, Weiyuan Wu, Brandon Lockhart, Song Bian, Jing Nathan Yan, Linghao Xu, Zhixuan Chi, Jeffrey M. Rzeszotarski, and Jiannan Wang. [DataPrep.EDA: Task-Centric Exploratory Data Analysis for Statistical Modeling in Python.](https://arxiv.org/abs/2104.00841) _SIGMOD 2021_.

BibTeX entry:

```bibtex
@inproceedings{dataprepeda2021,
  author    = {Jinglin Peng and Weiyuan Wu and Brandon Lockhart and Song Bian and Jing Nathan Yan and Linghao Xu and Zhixuan Chi and Jeffrey M. Rzeszotarski and Jiannan Wang},
  title     = {DataPrep.EDA: Task-Centric Exploratory Data Analysis for Statistical Modeling in Python},
  booktitle = {Proceedings of the 2021 International Conference on Management of Data (SIGMOD '21), June 20--25, 2021, Virtual Event, China},
  year      = {2021}
}
```
