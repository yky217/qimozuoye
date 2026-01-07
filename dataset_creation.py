"""
创建网球比赛序列数据集
输入：预处理后的数据
输出：序列化的数据集
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class TennisSequenceDataset(Dataset):
    """网球比赛序列数据集"""
    
    def __init__(self, df, feature_cols, sequence_length=20, target_type='next_point'):
        """
        初始化数据集
        
        参数:
            df: 包含特征的数据框
            feature_cols: 特征列列表
            sequence_length: 序列长度
            target_type: 目标类型 ('next_point' 或 'next_game')
        """
        self.df = df
        self.feature_cols = feature_cols
        self.sequence_length = sequence_length
        self.target_type = target_type
        self.sequences = []
        self.targets = []
        self.match_ids = []
        self.point_indices = []
        
        print(f"创建序列数据集:")
        print(f"- 序列长度: {sequence_length}")
        print(f"- 目标类型: {target_type}")
        print(f"- 特征数量: {len(feature_cols)}")
        
        # 按比赛分组创建序列
        total_sequences = 0
        
        # 确保数据已排序
        if 'match_id' in df.columns and 'point_no' in df.columns:
            df = df.sort_values(['match_id', 'point_no']).reset_index(drop=True)
        
        for match_idx, match_id in enumerate(df['match_id'].unique()):
            match_data = df[df['match_id'] == match_id].reset_index(drop=True)
            
            if len(match_data) <= sequence_length:
                continue
            
            for i in range(len(match_data) - sequence_length):
                try:
                    # 输入序列
                    seq_features = match_data.iloc[i:i+sequence_length][feature_cols].values
                    
                    # 检查特征矩阵维度是否正确
                    if seq_features.ndim != 2:
                        continue
                    if seq_features.shape[0] != sequence_length or seq_features.shape[1] != len(feature_cols):
                        continue
                    
                    # 目标值
                    if target_type == 'next_point':
                        # 预测下一分赢家
                        if 'point_victor' in match_data.columns:
                            target = int(match_data.iloc[i+sequence_length]['point_victor'] == 1)
                        else:
                            continue
                    else:  # 'next_game'
                        # 预测下一局赢家
                        next_game_idx = i+sequence_length
                        target = -1
                        
                        # 找到下一局开始时的游戏赢家
                        for j in range(next_game_idx, min(next_game_idx+20, len(match_data))):
                            game_victor = match_data.iloc[j]['game_victor']
                            if game_victor > 0:
                                target = int(game_victor == 1)
                                break
                        
                        if target == -1:
                            continue
                    
                    self.sequences.append(seq_features)
                    self.targets.append(target)
                    self.match_ids.append(match_id)
                    self.point_indices.append(i+sequence_length)
                    total_sequences += 1
                    
                except Exception as e:
                    # 跳过有问题的序列
                    continue
            
            if (match_idx + 1) % 5 == 0 or match_idx == len(df['match_id'].unique()) - 1:
                print(f"  处理比赛 {match_idx+1}/{len(df['match_id'].unique())}: "
                      f"创建 {total_sequences} 个序列")
        
        print(f"\n✓ 创建完成:")
        print(f"- 总序列数: {len(self.sequences)}")
        if len(self.targets) > 0:
            pos_count = sum(self.targets)
            neg_count = len(self.targets) - pos_count
            print(f"- 正样本数: {pos_count} ({pos_count/len(self.targets)*100:.1f}%)")
            print(f"- 负样本数: {neg_count} ({neg_count/len(self.targets)*100:.1f}%)")
        else:
            print("警告: 未创建任何序列")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = torch.FloatTensor(self.sequences[idx])
        target = torch.LongTensor([self.targets[idx]])
        return sequence, target
    
    def analyze_distribution(self):
        """分析数据分布"""
        print("\n数据分布分析:")
        print("-" * 40)
        
        if len(self.targets) == 0:
            print("没有数据可分析")
            return None
        
        # 目标分布
        targets_array = np.array(self.targets)
        unique, counts = np.unique(targets_array, return_counts=True)
        
        print("目标值分布:")
        for value, count in zip(unique, counts):
            percentage = count / len(targets_array) * 100
            print(f"  类别 {value}: {count} ({percentage:.1f}%)")
        
        # 序列长度分布（可选）
        if hasattr(self, 'match_ids'):
            match_counts = {}
            for match_id in self.match_ids:
                match_counts[match_id] = match_counts.get(match_id, 0) + 1
            
            print(f"\n比赛贡献度:")
            print(f"  总比赛数: {len(match_counts)}")
            print(f"  平均每场比赛贡献: {len(self.sequences)/len(match_counts):.1f} 个序列")
        
        return targets_array

def visualize_dataset(dataset, title="数据集分析"):
    """可视化数据集"""
    if len(dataset.sequences) == 0:
        print("警告: 数据集为空，无法可视化")
        return
    
    targets = np.array(dataset.targets)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 1. 目标分布
    if len(targets) > 0:
        axes[0].pie([sum(targets), len(targets)-sum(targets)], 
                    labels=['Player1 Win', 'Player2 Win'],
                    autopct='%1.1f%%',
                    colors=['#ff6b6b', '#4ecdc4'])
        axes[0].set_title('目标值分布')
    else:
        axes[0].text(0.5, 0.5, '无数据', ha='center', va='center')
        axes[0].set_title('目标值分布')
    
    # 2. 序列特征示例
    if len(dataset.sequences) > 0:
        sample_seq = dataset.sequences[0]
        if sample_seq.ndim == 2:
            im = axes[1].imshow(sample_seq.T, aspect='auto', cmap='viridis')
            axes[1].set_xlabel('时间步')
            axes[1].set_ylabel('特征')
            axes[1].set_title(f'序列示例 ({sample_seq.shape[1]}个特征)')
            plt.colorbar(im, ax=axes[1])
        else:
            axes[1].text(0.5, 0.5, '序列维度错误', ha='center', va='center')
            axes[1].set_title('序列示例')
    else:
        axes[1].text(0.5, 0.5, '无序列数据', ha='center', va='center')
        axes[1].set_title('序列示例')
    
    # 3. 特征重要性（相关性）
    if len(dataset.sequences) > 0:
        try:
            all_features = np.vstack(dataset.sequences)
            if all_features.ndim == 2:
                feature_corr = np.corrcoef(all_features.T)
                im = axes[2].imshow(feature_corr, cmap='coolwarm', vmin=-1, vmax=1)
                axes[2].set_xlabel('特征索引')
                axes[2].set_ylabel('特征索引')
                axes[2].set_title('特征相关性矩阵')
                plt.colorbar(im, ax=axes[2])
            else:
                axes[2].text(0.5, 0.5, '特征矩阵维度错误', ha='center', va='center')
                axes[2].set_title('特征相关性矩阵')
        except:
            axes[2].text(0.5, 0.5, '无法计算相关性', ha='center', va='center')
            axes[2].set_title('特征相关性矩阵')
    else:
        axes[2].text(0.5, 0.5, '无特征数据', ha='center', va='center')
        axes[2].set_title('特征相关性矩阵')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # 打印特征列
    print("\n特征列列表:")
    for i, col in enumerate(dataset.feature_cols, 1):
        print(f"  {i:2d}. {col}")

def create_data_loaders(dataset, batch_size=32, test_size=0.2, random_state=42):
    """创建数据加载器"""
    print(f"\n创建数据加载器:")
    print(f"- 批大小: {batch_size}")
    print(f"- 测试集比例: {test_size*100}%")
    
    if len(dataset) == 0:
        print("错误: 数据集为空")
        return None, None, None, None
    
    # 划分数据集
    train_size = int(len(dataset) * (1 - test_size))
    val_size = len(dataset) - train_size
    
    if train_size == 0 or val_size == 0:
        print("错误: 数据集太小，无法划分")
        return None, None, None, None
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(random_state)
    )
    
    print(f"- 训练集: {len(train_dataset)} 个样本")
    print(f"- 验证集: {len(val_dataset)} 个样本")
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 分析批数据
    try:
        sample_batch = next(iter(train_loader))
        sequences_batch, targets_batch = sample_batch
        
        print(f"\n批数据形状:")
        print(f"- 序列: {sequences_batch.shape} (批大小×序列长度×特征数)")
        print(f"- 目标: {targets_batch.shape}")
        
        # 检查维度是否正确
        if sequences_batch.ndim != 3:
            print(f"错误: 序列维度应为3，实际为{sequences_batch.ndim}")
            print(f"具体形状: {sequences_batch.shape}")
    except Exception as e:
        print(f"警告: 无法获取批数据样本 - {str(e)}")
    
    return train_loader, val_loader, train_dataset, val_dataset

def main():
    """主函数"""
    print("=" * 60)
    print("创建网球比赛序列数据集")
    print("=" * 60)
    
    try:
        # 1. 加载处理后的数据
        print("1. 加载数据...")
        df = pd.read_csv('processed_tennis_data.csv')
        print(f"   加载 {len(df)} 行数据")
        print(f"   比赛数量: {df['match_id'].nunique()}")
        
        # 2. 定义特征列 - 选择数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 移除不需要的列
        exclude_cols = ['point_victor', 'game_victor', 'set_victor', 
                       'server', 'serve_no', 'p1_break_pt_missed', 
                       'p2_break_pt_missed']
        
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        # 确保有足够的特征
        if len(feature_cols) < 5:
            # 添加所有数值列
            feature_cols = numeric_cols[:20]  # 限制特征数量
        
        print(f"   选择 {len(feature_cols)} 个特征列")
        print(f"   前10个特征: {feature_cols[:10]}")
        
        # 3. 创建数据集
        print("\n2. 创建序列数据集...")
        point_dataset = TennisSequenceDataset(
            df, feature_cols, sequence_length=20, target_type='next_point'
        )
        
        game_dataset = TennisSequenceDataset(
            df, feature_cols, sequence_length=20, target_type='next_game'
        )
        
        # 4. 分析数据集
        print("\n3. 分析数据集...")
        point_dataset.analyze_distribution()
        
        # 5. 可视化
        print("\n4. 可视化数据集...")
        visualize_dataset(point_dataset, "下一分预测数据集")
        
        # 6. 创建数据加载器
        print("\n5. 创建数据加载器...")
        train_loader, val_loader, train_dataset, val_dataset = create_data_loaders(
            point_dataset, batch_size=32, test_size=0.2
        )
        
        if train_loader is None or val_loader is None:
            print("错误: 无法创建数据加载器")
            return None
        
        print("\n" + "=" * 60)
        print("序列数据集创建完成!")
        print("=" * 60)
        
        return {
            'df': df,
            'feature_cols': feature_cols,
            'point_dataset': point_dataset,
            'game_dataset': game_dataset,
            'train_loader': train_loader,
            'val_loader': val_loader,
            'train_dataset': train_dataset,
            'val_dataset': val_dataset
        }
        
    except FileNotFoundError:
        print("错误: 找不到 processed_tennis_data.csv")
        print("请先运行 01_data_preprocessing.py")
        return None
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    data_dict = main()