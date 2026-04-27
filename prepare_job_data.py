import pandas as pd

RAW_PATH = "data/job_record.txt"
CSV_PATH = "data/job_record.csv"


def parse_raw_job_record(raw_path: str, csv_path: str, chunksize: int = 100_000):
    """
    将 Slurm sacct 风格的 job_record.txt 解析成 CSV。
    注意：公司环境里 sacct 导出的 txt 可能不是 UTF-8，这里显式放宽编码。
    """
    # 根据你 head 出来的列名手动定义（可以再对照一下完整表头）
    col_names = [
        "JobID", "User", "Group", "Account",
        "Partition", "QOS", "JobName", "State",
        "ReqCPUS", "ReqNodes", "ReqMem", "TimelimitR",
        "Submit", "ElapsedRaw", "Timelimit", "Elapsed",
    ]

    # 显式指定 encoding / errors，避免 UnicodeDecodeError
    reader = pd.read_fwf(  # 固定宽度字段，比空格分割更稳
        raw_path,
        header=0,
        names=col_names,
        dtype=str,  # 先全部当作字符串，后面再手动转类型
        chunksize=chunksize,
        encoding="latin1",  # 对任意 0–255 字节都能解码，不会抛 UnicodeDecodeError
        # 如果将来发现有明显乱码，可以改成 encoding="utf-8", errors="ignore"
    )

    first_chunk = True
    for chunk in reader:
        # 去掉全空行
        chunk = chunk.dropna(how="all")
        # 追加写入 CSV
        chunk.to_csv(
            csv_path,
            mode="w" if first_chunk else "a",
            index=False,
            header=first_chunk,
        )
        first_chunk = False


if __name__ == "__main__":
    parse_raw_job_record(RAW_PATH, CSV_PATH)