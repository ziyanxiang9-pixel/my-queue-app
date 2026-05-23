import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as op
import plotly.express as px
from plotly.subplots import make_subplots

# ----------------- 页面基础配置 -----------------
st.set_page_config(page_title="M/E2/1 排队系统仿真", layout="wide")
st.title("📊 M/E2/1 排队系统的仿真与可视化分析")
st.markdown("由 AI 驱动的极速高分期中小组作业面板 — 单窗口奶茶店模拟器")

# ----------------- 侧边栏参数控制 -----------------
st.sidebar.header("⚙️ 系统参数设置")
lam = st.sidebar.slider("到达率 $\lambda$ (每分钟来几个人)", 0.1, 2.0, 0.5, 0.05)
mu = st.sidebar.slider("服务率 $\mu$ (每分钟能做几杯)", 0.6, 3.0, 1.0, 0.05)
rho = lam / mu

if rho >= 1:
    st.sidebar.error(f"警告：当前系统负载 $\\rho = {rho:.2f} \\ge 1$。系统将无限积压，无法进入稳态！请调低 $\\lambda$ 或调高 $\\mu$。")
else:
    st.sidebar.success(f"系统运行良好：当前系统负载 $\\rho = {rho:.2f} < 1$")

num_tasks = 1000

# ----------------- 核心驱动仿真算法 (M/E2/1) -----------------
@st.cache_data
def run_simulation(lam, mu, num_tasks, seed=42):
    np.random.seed(seed)
    # 泊松到达：到期间隔服从指数分布
    inter_arrival = np.random.exponential(1/lam, num_tasks)
    arrival_times = np.cumsum(inter_arrival)
    
    # Erlang-2服务时间：两个独立且参数为2*mu的指数分布之和
    service_times = np.random.exponential(1/(2*mu), num_tasks) + np.random.exponential(1/(2*mu), num_tasks)
    
    start_services = np.zeros(num_tasks)
    leave_times = np.zeros(num_tasks)
    
    start_services[0] = arrival_times[0]
    leave_times[0] = start_services[0] + service_times[0]
    
    for i in range(1, num_tasks):
        start_services[i] = max(arrival_times[i], leave_times[i-1])
        leave_times[i] = start_services[i] + service_times[i]
        
    waiting_times = start_services - arrival_times
    
    # 计算 N_k (第k个任务离开时系统中的任务数)
    n_k = np.zeros(num_tasks, dtype=int)
    for k in range(num_tasks):
        t_leave = leave_times[k]
        arrived = np.sum(arrival_times <= t_leave)
        left = k + 1
        n_k[k] = arrived - left
        
    return arrival_times, start_services, leave_times, waiting_times, n_k, service_times

# 运行单次仿真获取数据
arrival_times, start_services, leave_times, waiting_times, n_k, service_times = run_simulation(lam, mu, num_tasks)

# 计算首次变空的时刻
first_empty_k = np.where(n_k == 0)[0]
first_empty_idx = first_empty_k[0] + 1 if len(first_empty_k) > 0 else None

# 创建标签页
tab1, tab2 = st.tabs(["🌐 第一部分：四过程联动可视化", "📈 第二部分：统计分析与收敛性研究"])

# ==========================================
# 标签页一：四过程联动可视化
# ==========================================
with tab1:
    st.subheader("同一次仿真运行中四个随机过程的演化")
    
    # 准备连续时间过程 X(t) 和 Y(t) 的时间网格
    events = []
    for i in range(num_tasks):
        events.append((arrival_times[i], 'arrival', i))
        events.append((leave_times[i], 'leave', i))
    events.sort(key=lambda x: x[0])
    
    t_grid = [0]
    x_t = [0]
    current_count = 0
    
    for t_event, type_event, idx in events:
        t_grid.append(t_event)
        x_t.append(current_count)
        if type_event == 'arrival':
            current_count += 1
        else:
            current_count -= 1
        t_grid.append(t_event)
        x_t.append(current_count)

    # 裁剪前40个任务以便清晰展示联动
    display_k = 40
    max_t_display = leave_times[display_k - 1]
    
    t_grid_filtered = [t for t in t_grid if t <= max_t_display]
    x_t_filtered = x_t[:len(t_grid_filtered)]
    
    # 联动大图绘制 (使用 Plotly Subplots)
    fig = make_subplots(rows=2, cols=2, 
                        subplot_titles=(
                            "1. {N_k} 过程图 (离散离散马氏链)", 
                            "2. {X_t} 过程图 (连续离散过程)",
                            "3. {W_k} 过程图 (离散连续过程)", 
                            "4. {Y_t} 过程图 (连续连续过程)"
                        ),
                        vertical_spacing=0.15, horizontal_spacing=0.1)
    
    # 1. N_k 散点变色
    colors = []
    for val in n_k[:display_k]:
        if val == 0: colors.append('green')
        elif 1 <= val <= 3: colors.append('orange')
        else: colors.append('red')
        
    fig.add_trace(op.Scatter(x=list(range(1, display_k+1)), y=n_k[:display_k], mode='markers',
                             marker=dict(color=colors, size=10), name="身后排队数 N_k", hovertemplate="顾客序号: %{x}<br>身后排队数: %{y}"), row=1, col=1)
    if first_empty_idx and first_empty_idx <= display_k:
        fig.add_annotation(x=first_empty_idx, y=0, text="首次变空", showarrow=True, arrowhead=1, ax=0, ay=-30, row=1, col=1)

    # 2. X_t 阶梯图
    fig.add_trace(op.Scatter(x=t_grid_filtered, y=x_t_filtered, mode='lines', name="实时总人数 X_t", line=dict(color='blue'), hovertemplate="时刻: %{x:.2f}分<br>店里总人数: %{y}"), row=1, col=2)
    # 理论参考线
    E_X = rho + (rho**2 * (1 + 0.5)) / (2 * (1 - rho))
    fig.add_shape(type="line", x0=0, y0=E_X, x1=max_t_display, y1=E_X, line=dict(color="purple", dash="dash"), row=1, col=2)

    # 3. W_k 散点+均线
    fig.add_trace(op.Scatter(x=list(range(1, display_k+1)), y=waiting_times[:display_k], mode='markers+lines', name="等待时间 W_k", line=dict(color='gray', dash='dot'), hovertemplate="顾客序号: %{x}<br>等待时间: %{y:.2f}分"), row=2, col=1)
    # 移动平均线
    df_w = pd.DataFrame({'w': waiting_times[:display_k]})
    ma_w = df_w['w'].rolling(window=5, min_periods=1).mean()
    fig.add_trace(op.Scatter(x=list(range(1, display_k+1)), y=ma_w, mode='lines', name="5点移动平均", line=dict(color='red', width=2)), row=2, col=1)

    # 4. Y_t 累计服务需求 (简化阶梯堆叠趋势展示)
    y_t_completed = np.cumsum(service_times[:display_k])
    fig.add_trace(op.Scatter(x=leave_times[:display_k], y=y_t_completed, mode='lines', name="已完成服务", fill='tozeroy', line=dict(color='rgba(0,128,0,0.5)')), row=2, col=2)

    fig.update_layout(height=700, showlegend=False, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)
    
    # 联动侧边直方图补充展示
    st.markdown("### 📊 等待时间 W_k 全样本直方图分布 (完整 1000 个任务)")
    fig_hist = px.histogram(pd.DataFrame({'Waiting Time': waiting_times}), x='Waiting Time', nbins=30, title="全样本等待时间分布 (体现稳态特性)")
    st.plotly_chart(fig_hist, use_container_width=True)

# ==========================================
# 标签页二：统计分析与收敛性研究 (独立仿真30次)
# ==========================================
with tab2:
    st.subheader("🔬 30次独立随机仿真运行的均值、方差与分布收敛性分析")
    
    # 固定研究的 k 个截面
    k_targets = [1, 5, 10, 50, 100, 200, 500, 1000]
    num_runs = 30
    
    # 矩阵存储所有运行的 N_k 数据
    nk_matrix = np.zeros((num_runs, num_tasks))
    
    for r in range(num_runs):
        _, _, _, _, n_k_run, _ = run_simulation(lam, mu, num_tasks, seed=100+r)
        nk_matrix[r, :] = n_k_run
        
    # 计算每个 k 的均值和方差
    means_nk = np.mean(nk_matrix, axis=0)
    vars_nk = np.var(nk_matrix, axis=0)
    
    # 1. 均值方差收敛图
    fig_conv = make_subplots(rows=1, cols=2, subplot_titles=("E[N_k] 样本均值收敛路径与95%置信区间", "Var[N_k] 样本方差收敛路径"))
    
    # 绘制 30 条淡淡的路径
    for r in range(num_runs):
        fig_conv.add_trace(op.Scatter(x=list(range(1, 200)), y=nk_matrix[r, :190], mode='lines', line=dict(color='rgba(200,200,200,0.2)'), showlegend=False), row=1, col=1)
        
    # 计算 95% 置信区间
    ci_half = 1.96 * np.sqrt(vars_nk / num_runs)
    
    fig_conv.add_trace(op.Scatter(x=list(range(1, 200)), y=means_nk[:190], mode='lines', name="样本平均 E[N_k]", line=dict(color='blue', width=2)), row=1, col=1)
    # 理论稳态线
    fig_conv.add_shape(type="line", x0=0, y0=E_X, x1=190, y1=E_X, line=dict(color="purple", dash="dash"), row=1, col=1)
    
    # 方差路径
    fig_conv.add_trace(op.Scatter(x=list(range(1, 200)), y=vars_nk[:190], mode='lines', name="样本方差 Var[N_k]", line=dict(color='orange', width=2)), row=1, col=2)
    
    fig_conv.update_layout(height=450, showlegend=True)
    st.plotly_chart(fig_conv, use_container_width=True)
    
    # 2. 分布演变小提琴图
    st.markdown("### 🎻 选定 k 截面下 N_k 的分布演变 (从瞬态到稳态的戏剧性过渡)")
    violin_data = []
    for k_val in k_targets:
        for r in range(num_runs):
            violin_data.append({'k 任务序号': f"k={k_val}", '身后排队数': nk_matrix[r, k_val-1]})
    df_violin = pd.DataFrame(violin_data)
    
    fig_violin = px.violin(df_violin, x='k 任务序号', y='身后排队数', box=True, points="all", title="N_k 随时间推移的概率分布形态变化")
    st.plotly_chart(fig_violin, use_container_width=True)
    
    # 3. 自相关分析
    st.markdown("### 🔗 N_k 过程的样本自相关函数 (ACF) 分析")
    series = pd.Series(nk_matrix[0, :])
    acf_vals = [series.autocorr(lag=l) for l in range(1, 41)]
    
    fig_acf = px.bar(x=list(range(1, 41)), y=acf_vals, labels={'x': '滞后阶数 (Lag)', 'y': '自相关系数'}, title="k=1000 时的样本自相关图")
    st.plotly_chart(fig_acf, use_container_width=True)