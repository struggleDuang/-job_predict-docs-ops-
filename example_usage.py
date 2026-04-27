"""
使用示例脚本
演示如何使用训练好的模型进行预测
"""

from predictor import JobRuntimePredictionService
import pandas as pd

def example_single_prediction():
    """单个作业预测示例"""
    print("=" * 60)
    print("示例1: 单个作业预测")
    print("=" * 60)
    
    # 初始化预测服务
    service = JobRuntimePredictionService(model_dir='./models')
    
    # 构造作业数据（模拟sacct输出格式）
    job_data = {
        'ReqCPUS': 8,           # 请求8个CPU核心
        'ReqMem': '16G',         # 请求16GB内存
        'Timelimit': '2:00:00',  # 时间限制2小时
        'Partition': 'low',      # 分区
        'User': 'donghang',      # 用户名
        'Group': 'users',        # 用户组
        'JobName': 'my_job',     # 作业名
        'QOS': 'normal'          # 服务质量
    }
    
    # 预测运行时长
    predicted_runtime = service.predict(job_data)
    
    print(f"\n作业信息:")
    print(f"  请求CPU: {job_data['ReqCPUS']}")
    print(f"  请求内存: {job_data['ReqMem']}")
    print(f"  时间限制: {job_data['Timelimit']}")
    print(f"  分区: {job_data['Partition']}")
    
    print(f"\n预测结果:")
    print(f"  运行时长: {predicted_runtime:.2f} 秒")
    print(f"  运行时长: {predicted_runtime/60:.2f} 分钟")
    print(f"  运行时长: {predicted_runtime/3600:.2f} 小时")


def example_batch_prediction():
    """批量预测示例"""
    print("\n" + "=" * 60)
    print("示例2: 批量预测")
    print("=" * 60)
    
    # 初始化预测服务
    service = JobRuntimePredictionService(model_dir='./models')
    
    # 构造多个作业数据
    jobs_data = pd.DataFrame([
        {
            'JobID': '1001',
            'JobName': 'job1',
            'ReqCPUS': 4,
            'ReqMem': '8G',
            'Timelimit': '1:00:00',
            'Partition': 'low',
            'User': 'user1'
        },
        {
            'JobID': '1002',
            'JobName': 'job2',
            'ReqCPUS': 16,
            'ReqMem': '32G',
            'Timelimit': '4:00:00',
            'Partition': 'middle',
            'User': 'user2'
        },
        {
            'JobID': '1003',
            'JobName': 'job3',
            'ReqCPUS': 32,
            'ReqMem': '64G',
            'Timelimit': '8:00:00',
            'Partition': 'high',
            'User': 'user3'
        },
    ])
    
    # 批量预测
    results = service.predict_batch(jobs_data)
    
    print("\n批量预测结果:")
    print(results[['JobID', 'JobName', 'ReqCPUS', 'ReqMem', 
                   'PredictedRuntimeMinutes', 'PredictedRuntimeHours']].to_string(index=False))


def example_from_sacct():
    """从sacct命令输出预测示例"""
    print("\n" + "=" * 60)
    print("示例3: 从sacct输出预测")
    print("=" * 60)
    
    print("\n首先需要导出sacct数据:")
    print("  sacct --format=JobID,JobName,ReqCPUS,ReqMem,Timelimit,Partition,User,Group,QOS --parsable2 > jobs.csv")
    print("\n然后使用:")
    print("  from predictor import predict_from_sacct_output")
    print("  results = predict_from_sacct_output('jobs.csv')")
    print("  print(results)")


if __name__ == '__main__':
    try:
        # 注意：需要先训练模型才能运行这些示例
        # python train.py --data HPC2N-2002-2.2-cln.swf
        
        example_single_prediction()
        example_batch_prediction()
        example_from_sacct()
        
    except FileNotFoundError as e:
        print(f"\n错误: {e}")
        print("\n请先训练模型:")
        print("  python train.py --data HPC2N-2002-2.2-cln.swf --model xgboost")
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
