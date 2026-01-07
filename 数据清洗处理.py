"""
网球比赛数据预处理和特征工程
输入：原始CSV数据
输出：预处理后的数据集
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath):
    """加载并预处理数据"""
    print("=" * 60)
    print("数据预处理开始")
    print("=" * 60)
    
    # 1. 加载数据
    filepath='2024_Wimbledon_featured_matches.csv'
    df = pd.read_csv(filepath)
    
    print(f"1. 原始数据形状: {df.shape}")
    print(f"   列数: {df.shape[1]}, 行数: {df.shape[0]}")
    print(f"   数据类型:\n{df.dtypes.value_counts()}")
    
    # 2. 数据检查
    print("\n2. 数据质量检查:")
    print("-" * 40)
    
    # 缺失值检查
    missing_counts = df.isnull().sum()
    missing_cols = missing_counts[missing_counts > 0]
    
    if len(missing_cols) > 0:
        print(f"发现 {len(missing_cols)} 列有缺失值:")
        for col, count in missing_cols.items():
            percentage = (count / len(df)) * 100
            print(f"   {col}: {count} 个缺失值 ({percentage:.2f}%)")
    else:
        print("没有发现缺失值")
    
    # 处理缺失值
    numeric_cols = ['p1_distance_run', 'p2_distance_run', 'rally_count', 'speed_mph']
    print(f"\n处理缺失值（使用均值填充）:")
    for col in numeric_cols:
        if col in df.columns:
            before = df[col].isnull().sum()
            df[col] = df[col].fillna(df[col].mean())
            after = df[col].isnull().sum()
            print(f"   {col}: {before} → {after} 个缺失值")
    
    return df

def create_momentum_features(df):
    """创建势头相关特征"""
    print("\n3. 特征工程 - 创建势头相关特征")
    print("-" * 40)
    
    original_cols = len(df.columns)
    
    # 1. 最近得分情况
    print("创建基本势头特征...")
    for player in [1, 2]:
        # 最近5分得分
        df[f'p{player}_recent_points'] = df.groupby('match_id')[f'p{player}_points_won'].rolling(
            window=5, min_periods=1).sum().reset_index(0, drop=True)
        
        # 连胜情况
        df[f'p{player}_win_streak'] = 0
        for match in df['match_id'].unique():
            match_mask = df['match_id'] == match
            points = df.loc[match_mask, 'point_victor'].values
            streak = 0
            streaks = []
            for p in points:
                if p == player:
                    streak += 1
                else:
                    streak = 0
                streaks.append(streak)
            df.loc[match_mask, f'p{player}_win_streak'] = streaks
        
        # 最近10分势头
        df[f'p{player}_momentum_10'] = df.groupby('match_id')[f'p{player}_points_won'].rolling(
            window=10, min_periods=1).mean().reset_index(0, drop=True)
    
    # 2. 比赛关键指标
    print("创建比赛关键指标...")
    df['is_critical_point'] = ((df['p1_score'].isin(['40', 'AD']) & 
                                df['p2_score'].isin(['40', 'AD']))) | \
                               (df['p1_break_pt'] == 1) | (df['p2_break_pt'] == 1).astype(int)
    
    # 3. 体能消耗
    df['p1_fatigue'] = df.groupby('match_id')['p1_distance_run'].cumsum() / 1000
    df['p2_fatigue'] = df.groupby('match_id')['p2_distance_run'].cumsum() / 1000
    
    # 4. 发球优势
    df['server_advantage'] = (df['server'] == df['point_victor']).astype(int)
    
    # 5. 比赛阶段
    df['match_progress'] = df['point_no'] / df.groupby('match_id')['point_no'].transform('max')
    
    new_cols = len(df.columns) - original_cols
    print(f"\n✓ 成功创建 {new_cols} 个新特征")
    print(f"   特征总数: {len(df.columns)}")
    
    return df

def normalize_features(df):
    """归一化特征"""
    print("\n4. 特征归一化")
    print("-" * 40)
    
    # 定义特征列
    feature_cols = [
        'p1_sets', 'p2_sets', 'p1_games', 'p2_games',
        'p1_points_won', 'p2_points_won',
        'p1_ace', 'p2_ace',
        'p1_winner', 'p2_winner',
        'p1_double_fault', 'p2_double_fault',
        'p1_unf_err', 'p2_unf_err',
        'p1_net_pt_won', 'p2_net_pt_won',
        'p1_distance_run', 'p2_distance_run',
        'rally_count',
        'p1_recent_points', 'p2_recent_points',
        'p1_win_streak', 'p2_win_streak',
        'p1_momentum_10', 'p2_momentum_10',
        'p1_fatigue', 'p2_fatigue',
        'is_critical_point',
        'server_advantage',
        'match_progress'
    ]
    
    # 只保留数据中存在的特征
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    print(f"归一化 {len(feature_cols)} 个特征:")
    for i, col in enumerate(feature_cols, 1):
        print(f"   {i:2d}. {col}")
    
    # 归一化
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    print("\n✓ 特征归一化完成")
    print(f"   归一化范围: [0, 1]")
    
    return df, scaler, feature_cols

def save_processed_data(df, output_path='processed_tennis_data.csv'):
    """保存处理后的数据"""
    print("\n5. 保存处理后的数据")
    print("-" * 40)
    
    df.to_csv(output_path, index=False)
    print(f"✓ 数据已保存到: {output_path}")
    print(f"   文件大小: {len(df)} 行 × {len(df.columns)} 列")
    
    return output_path

def main():
    """主函数"""
    # 输入文件路径
    input_file = '2024_Wimbledon_featured_matches.csv'
    
    try:
        # 1. 加载和预处理
        df = load_and_preprocess_data(input_file)
        
        # 2. 特征工程
        df = create_momentum_features(df)
        
        # 3. 特征归一化
        df, scaler, feature_cols = normalize_features(df)
        
        # 4. 保存数据
        output_file = save_processed_data(df)
        
        # 5. 显示样本数据
        print("\n6. 处理后的数据样本")
        print("-" * 40)
        print("前5行数据:")
        print(df[['player1', 'player2', 'point_no', 'point_victor', 
                 'p1_momentum_10', 'p2_momentum_10']].head())
        
        # 6. 统计信息
        print("\n7. 数据统计信息")
        print("-" * 40)
        print(f"比赛场次: {df['match_id'].nunique()}")
        print(f"总分数: {len(df)}")
        print(f"选手1平均获胜概率: {df['point_victor'].mean()*100:.1f}%")
        
        print("\n" + "=" * 60)
        print("数据预处理完成!")
        print("=" * 60)
        
        return df, scaler, feature_cols, output_file
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
        print("请确保文件路径正确")
        return None
    except Exception as e:
        print(f"错误: {str(e)}")
        return None

if __name__ == "__main__":
    df, scaler, feature_cols, output_file = main()