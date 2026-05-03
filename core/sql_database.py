"""
Custom SQLDatabase subclass that supports multiple schemas simultaneously.
Extracted from the original ChatBotFunction — this was the most complex
piece of shared logic repeated across all three chatbot files.
"""
from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

from sqlalchemy import MetaData, create_engine, inspect, text
from sqlalchemy.engine import Engine, Result, URL
from sqlalchemy.schema import CreateTable
from sqlalchemy.sql.expression import Executable
from langchain import SQLDatabase as _SQLDatabase


class MultiSchemaSQLDatabase(_SQLDatabase):
    """
    Extends LangChain's SQLDatabase to support querying across
    multiple SQL Server schemas (e.g. resource, project, master).
    """

    def __init__(
        self,
        engine: Engine,
        schemas: List[str],
        metadata: Optional[MetaData] = None,
        ignore_tables: Optional[List[str]] = None,
        include_tables: Optional[List[str]] = None,
        sample_rows_in_table_info: int = 3,
        indexes_in_table_info: bool = False,
        custom_table_info: Optional[dict] = None,
        view_support: bool = False,
        max_string_length: int = 300,
    ):
        self._engine   = engine
        self._schema   = None
        self._schemas  = schemas

        if include_tables and ignore_tables:
            raise ValueError("Cannot specify both include_tables and ignore_tables")

        self._inspector = inspect(self._engine)

        self._all_tables_per_schema = {
            schema: set(
                self._inspector.get_table_names(schema=schema)
                + (self._inspector.get_view_names(schema=schema) if view_support else [])
            )
            for schema in self._schemas
        }
        self._all_tables = set(
            f"{schema}.{name}"
            for schema, names in self._all_tables_per_schema.items()
            for name in names
        )

        self._include_tables = set(include_tables) if include_tables else set()
        if self._include_tables:
            missing = self._include_tables - self._all_tables
            if missing:
                raise ValueError(f"include_tables {missing} not found in database")

        self._ignore_tables = set(ignore_tables) if ignore_tables else set()
        if self._ignore_tables:
            missing = self._ignore_tables - self._all_tables
            if missing:
                raise ValueError(f"ignore_tables {missing} not found in database")

        usable = self.get_usable_table_names()
        self._usable_tables = set(usable) if usable else self._all_tables

        if not isinstance(sample_rows_in_table_info, int):
            raise TypeError("sample_rows_in_table_info must be an integer")

        self._sample_rows_in_table_info = sample_rows_in_table_info
        self._indexes_in_table_info     = indexes_in_table_info
        self._custom_table_info         = custom_table_info or {}
        self._max_string_length         = max_string_length
        self._metadata                  = metadata or MetaData()

        for schema in self._schemas:
            self._metadata.reflect(
                views=view_support,
                bind=self._engine,
                only=[v.split(".")[-1] for v in self._usable_tables if v.startswith(schema)],
                schema=schema,
            )

        for t in self._metadata.sorted_tables:
            t.id = f"{t.schema}.{t.name}"

    @classmethod
    def from_uri(
        cls,
        database_uri: str,
        schemas: Optional[List[str]] = None,
        engine_args: Optional[dict] = None,
        **kwargs: Any,
    ) -> "MultiSchemaSQLDatabase":
        engine = create_engine(database_uri, **(engine_args or {}))
        return cls(engine, schemas=schemas, **kwargs)

    @classmethod
    def from_credentials(cls, cfg: dict, schemas: List[str]) -> "MultiSchemaSQLDatabase":
        """Convenience constructor — builds the MSSQL URL from a config dict."""
        url = URL.create(
            "mssql+pyodbc",
            username=cfg["db_username"],
            password=cfg["db_password"],
            host=cfg["db_host"],
            port=cfg["db_port"],
            database=cfg["db_name"],
            query={"driver": "ODBC Driver 17 for SQL Server"},
        )
        return cls.from_uri(str(url), schemas=schemas)

    def _execute(
        self,
        command: Union[str, Executable],
        fetch: Literal["all", "one", "cursor"] = "all",
        *,
        parameters: Optional[Dict[str, Any]] = None,
        execution_options: Optional[Dict[str, Any]] = None,
    ) -> Union[Sequence[Dict[str, Any]], Result]:
        parameters        = parameters or {}
        execution_options = execution_options or {}

        with self._engine.begin() as connection:
            # MSSQL needs no schema-switch statement — handled via schema-qualified names
            if self.dialect == "mssql":
                pass

            try:
                if isinstance(command, str):
                    command = text(command)
                elif not isinstance(command, Executable):
                    raise TypeError(f"Unknown query type: {type(command)}")
            except Exception as e:
                logger.error("Command preparation error: %s", e)

            cursor = connection.execute(command, parameters,
                                        execution_options=execution_options)

            if cursor.returns_rows:
                if fetch == "all":
                    return [x._asdict() for x in cursor.fetchall()]
                elif fetch == "one":
                    first = cursor.fetchone()
                    return [] if first is None else [first._asdict()]
                elif fetch == "cursor":
                    return cursor
                else:
                    raise ValueError("fetch must be 'one', 'all', or 'cursor'")
        return []

    def get_table_info(self, table_names: Optional[List[str]] = None) -> str:
        all_names = self.get_usable_table_names()
        if table_names is not None:
            missing = set(table_names).difference(all_names)
            if missing:
                raise ValueError(f"table_names {missing} not found in database")
            all_names = table_names

        meta_tables = [
            tbl for tbl in self._metadata.sorted_tables
            if tbl.id in set(all_names)
            and not (self.dialect == "sqlite" and tbl.name.startswith("sqlite_"))
        ]

        tables = []
        for table in meta_tables:
            if self._custom_table_info and table.name in self._custom_table_info:
                tables.append(self._custom_table_info[table.name])
                continue

            create_table = str(CreateTable(table).compile(self._engine)).rstrip()
            table_info   = create_table
            has_extra    = self._indexes_in_table_info or self._sample_rows_in_table_info

            if has_extra:
                table_info += "\n\n/*"
            if self._indexes_in_table_info:
                table_info += f"\n{self._get_table_indexes(table)}\n"
            if self._sample_rows_in_table_info:
                table_info += f"\n{self._get_sample_rows(table)}\n"
            if has_extra:
                table_info += "*/"

            tables.append(table_info)

        return "\n\n".join(tables)