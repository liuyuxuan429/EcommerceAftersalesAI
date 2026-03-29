import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re
from collections import Counter

# 页面配置
st.set_page_config(
    page_title="电商售后智能诊断看板",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main { background-color: #f5f7fa; }
    .stMetric {
        background-color: white;
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stMetric label {
        color: #64748b !important;
        font-size: 14px !important;
        font-weight: 500 !important;
    }
    .stMetric .css-1xarl3l {
        color: #1e40af !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }
    h1 {
        color: #1e3a8a !important;
        font-weight: 700 !important;
        border-bottom: 3px solid #3b82f6;
        padding-bottom: 10px;
    }
    h3 {
        color: #334155 !important;
        font-weight: 600 !important;
        margin-top: 20px !important;
    }
    .warning-banner {
        background: linear-gradient(90deg, #fef3c7 0%, #fde68a 100%);
        border-left: 4px solid #f59e0b;
        padding: 12px;
        border-radius: 6px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_analyzed_data():
    """加载AI分析结果（analyzed_results.csv）"""
    try:
        # 尝试多个路径
        paths = ["analyzed_results.csv", "..\\03-Agent\\analyzed_results.csv", "analyzed_results.csv"]
        for path in paths:
            try:
                df = pd.read_csv(path)
                break
            except:
                continue
        else:
            return pd.DataFrame()
        
        # 时间字段转换
        time_cols = ['complaint_time', 'receipt_time', 'outbound_time', 'pickup_time']
        for col in time_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        if 'fully_consistent' in df.columns:
            df['fully_consistent'] = df['fully_consistent'].astype(bool)
            
        return df
    except Exception as e:
        st.error(f"分析数据加载失败: {str(e)}")
        return pd.DataFrame()

@st.cache_data
def load_complaints_data():
    """加载原始投诉数据（complaints.csv）"""
    try:
        df = pd.read_csv("..\\02-Data\\complaints.csv")
        # 转换时间字段用于趋势图
        if 'complaint_time' in df.columns:
            df['complaint_time'] = pd.to_datetime(df['complaint_time'], errors='coerce')
            df['complaint_date'] = df['complaint_time'].dt.date
        return df
    except Exception as e:
        st.error(f"投诉数据加载失败: {str(e)}")
        return pd.DataFrame()

def calculate_accuracy_metrics(df):
    """计算AI和规则引擎的准确率"""
    if df.empty or 'fully_consistent' not in df.columns or 'correct_side' not in df.columns:
        return 0, 0, 0, 0, 0

    total_count = len(df)
    valid_df = df[df['correct_side'] != '无效数据'].copy()
    valid_count = len(valid_df)
    invalid_count = total_count - valid_count
    
    if valid_count == 0:
        return 0, 0, 0, 0, total_count

    # AI正确：fully_consistent为TRUE，或该字段为FALSE但correct_side为AI
    ai_correct = len(valid_df[
        (valid_df['fully_consistent'] == True) | 
        ((valid_df['fully_consistent'] == False) & (valid_df['correct_side'] == 'AI'))
    ])
    
    # 规则引擎正确
    rule_correct = len(valid_df[
        (valid_df['fully_consistent'] == True) | 
        ((valid_df['fully_consistent'] == False) & (valid_df['correct_side'] == '规则引擎'))
    ])
    
    ai_accuracy = (ai_correct / valid_count) * 100 if valid_count > 0 else 0
    rule_accuracy = (rule_correct / valid_count) * 100 if valid_count > 0 else 0
    full_consistency = (valid_df['fully_consistent'].sum() / valid_count) * 100 if valid_count > 0 else 0
    
    return ai_accuracy, rule_accuracy, full_consistency, valid_count, invalid_count

def get_effective_value(row, ai_col, rule_col, default_col=None):
    """根据correct_side获取有效值"""
    if row.get('correct_side') == 'AI' and pd.notna(row.get(ai_col)):
        return row[ai_col]
    elif row.get('correct_side') == '规则引擎' and pd.notna(row.get(rule_col)):
        return row[rule_col]
    else:
        # 默认返回rule的值，或任意非空值
        if default_col and pd.notna(row.get(default_col)):
            return row[default_col]
        return row.get(rule_col) if pd.notna(row.get(rule_col)) else row.get(ai_col)

def extract_keywords(text_series, top_n=10):
    """提取高频关键词"""
    stop_words = {'了', '的', '是', '我', '你', '这', '那', '啊', '吧', '呢', '吗', '很', '都', '就', 
                  '和', '与', '或', '在', '有', '被', '把', '给', '让', '要', '会', '能', '可以', '就是', '不是',
                  '什么', '怎么', '为什么', '还是', '但是', '然后', '因为', '所以', '虽然', '而且'}
    
    all_text = ' '.join(text_series.fillna('').astype(str))
    words = re.findall(r'[\u4e00-\u9fa5]{2,}|[a-zA-Z]+', all_text)
    words = [w for w in words if w not in stop_words and len(w) > 1]
    return Counter(words).most_common(top_n)

def main():
    # 标题区域
    col_title, col_status = st.columns([3, 1])
    with col_title:
        st.title("🔧 电商售后智能诊断与工单路由系统")
        st.caption("AI-Driven After-Sales Intelligence & Ticketing Routing | 业务分析看板")
    
    with col_status:
        st.markdown(f"""
        <div style="text-align: right; color: #64748b; font-size: 12px; margin-top: 10px;">
            <span style="background: #dbeafe; padding: 4px 8px; border-radius: 4px; color: #1e40af;">
                ● 系统运行中
            </span>
            <br>数据更新时间: {datetime.now().strftime("%Y-%m-%d %H:%M")}
        </div>
        """, unsafe_allow_html=True)

    # 加载两个数据源
    df_analyzed = load_analyzed_data()
    df_complaints = load_complaints_data()
    
    if df_analyzed.empty:
        st.warning("⚠️ 未找到 analyzed_results.csv，请确保数据文件在当前目录")
        return
    
    # 使用session_state存储编辑后的数据，实现修改后统计更新
    if 'df_edited' not in st.session_state:
        st.session_state.df_edited = df_analyzed.copy()
    
    # 侧边栏过滤器（基于analyzed数据）
    with st.sidebar:
        st.header("🔍 工单筛选器")
        st.markdown("---")
        
        df_filtered = st.session_state.df_edited.copy()
        
        # 优先级筛选
        if 'priority' in df_filtered.columns:
            priority_options = sorted(df_filtered['priority'].dropna().unique().tolist())
            selected_priorities = st.multiselect("优先级 (Priority)", options=priority_options, default=priority_options)
            if selected_priorities:
                df_filtered = df_filtered[df_filtered['priority'].isin(selected_priorities)]
        
        # 根因类型筛选（基于当前correct_side决定的根因）
        # 需要先计算有效的根因用于筛选
        if 'ai_root_cause' in df_filtered.columns or 'rule_root_cause' in df_filtered.columns:
            df_filtered['effective_root_cause'] = df_filtered.apply(
                lambda row: get_effective_value(row, 'ai_root_cause', 'rule_root_cause'), axis=1
            )
            root_cause_options = sorted(df_filtered['effective_root_cause'].dropna().unique().tolist())
            selected_root_causes = st.multiselect("根因类型 (Root Cause)", options=root_cause_options, default=root_cause_options)
            if selected_root_causes:
                df_filtered = df_filtered[df_filtered['effective_root_cause'].isin(selected_root_causes)]
        
        # 责任部门筛选（同样基于effective）
        if 'ai_department' in df_filtered.columns or 'rule_department' in df_filtered.columns:
            df_filtered['effective_dept'] = df_filtered.apply(
                lambda row: get_effective_value(row, 'ai_department', 'rule_department', 'department'), axis=1
            )
            dept_options = sorted(df_filtered['effective_dept'].dropna().unique().tolist())
            selected_depts = st.multiselect("责任部门 (Department)", options=dept_options, default=dept_options)
            if selected_depts:
                df_filtered = df_filtered[df_filtered['effective_dept'].isin(selected_depts)]
        
        # 时间范围（从complaints.csv获取）
        if not df_complaints.empty and 'complaint_date' in df_complaints.columns:
            st.markdown("---")
            valid_dates = df_complaints['complaint_date'].dropna()
            if not valid_dates.empty:
                date_min = valid_dates.min()
                date_max = valid_dates.max()
                selected_date_range = st.date_input("时间范围 (Date Range)", value=(date_min, date_max), min_value=date_min, max_value=date_max)
                if len(selected_date_range) == 2:
                    start_date, end_date = selected_date_range
                    # 过滤analyzed数据，基于order_id关联
                    if 'order_id' in df_complaints.columns and 'order_id' in df_filtered.columns:
                        valid_ids = df_complaints[(df_complaints['complaint_date'] >= start_date) & (df_complaints['complaint_date'] <= end_date)]['order_id'].tolist()
                        df_filtered = df_filtered[df_filtered['order_id'].isin(valid_ids)]
        
        st.markdown("---")
        st.info(f"**当前筛选结果**: {len(df_filtered)} 条工单")
        
        if st.button("🔄 重置所有筛选"):
            st.session_state.df_edited = df_analyzed.copy()
            st.rerun()

    if len(df_filtered) == 0:
        st.warning("⚠️ 当前筛选条件下无数据")
        return
    
    # KPI指标（基于筛选后的数据）
    total_tickets = len(df_filtered)
    ai_acc, rule_acc, consistency, valid_base, invalid_base = calculate_accuracy_metrics(df_filtered)
    
    # P0占比（基于effective_priority或priority）
    if 'ai_priority' in df_filtered.columns or 'rule_priority' in df_filtered.columns:
        df_filtered['effective_priority'] = df_filtered.apply(
            lambda row: get_effective_value(row, 'ai_priority', 'rule_priority', 'priority'), axis=1
        )
        p0_count = len(df_filtered[df_filtered['effective_priority'].astype(str).str.startswith('P0')])
    else:
        p0_count = len(df_filtered[df_filtered['priority'].astype(str).str.startswith('P0')])
    p0_rate = (p0_count / total_tickets) * 100 if total_tickets > 0 else 0
    
    # 显示KPI卡
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="总工单数 / 有效占比", value=f"{total_tickets}", 
                 delta=f"{valid_base} 条有效 ({(valid_base/total_tickets)*100:.1f}%)",
                 help=f"排除 {invalid_base} 条无效数据")
    with col2:
        st.metric(label="AI识别准确率", value=f"{ai_acc:.1f}%",
                 delta=f"规则引擎: {rule_acc:.1f}%")
    with col3:
        st.metric(label="P0级高危工单占比", value=f"{p0_rate:.1f}%",
                 delta=f"{p0_count} 条需紧急处理", delta_color="inverse" if p0_rate > 10 else "normal")
    
    if ai_acc < 85 and ai_acc > 0:
        st.markdown(f"""
        <div class="warning-banner">
            <strong>⚠️ 准确率预警</strong>：当前AI准确率为 {ai_acc:.1f}%，低于目标阈值 85%
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 图表区域 - 第一行
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("#### 📈 根因类型分布（基于判定正确方）")
        # 使用effective_root_cause进行统计
        if 'effective_root_cause' in df_filtered.columns:
            cause_counts = df_filtered['effective_root_cause'].value_counts()
            if not cause_counts.empty:
                colors = px.colors.sequential.Blues_r[1:len(cause_counts)+1]
                fig_pie = px.pie(values=cause_counts.values, names=cause_counts.index, 
                                color_discrete_sequence=colors, hole=0.4)
                fig_pie.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20),
                                     legend=dict(orientation="h", yanchor="bottom", y=-0.2))
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("暂无根因分布数据")
        else:
            st.info("缺少根因数据列")
    
    with col_chart2:
        st.markdown("#### 📊 责任部门工单量对比（基于判定正确方）")
        if 'effective_dept' in df_filtered.columns:
            dept_counts = df_filtered['effective_dept'].value_counts().reset_index()
            if not dept_counts.empty:
                dept_counts.columns = ['部门', '工单量']
                fig_bar = px.bar(dept_counts, x='部门', y='工单量', color='工单量', 
                                color_continuous_scale='Blues', text='工单量')
                fig_bar.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=60),
                                     xaxis_tickangle=-45, showlegend=False)
                fig_bar.update_traces(textposition='outside')
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("暂无部门数据")
        else:
            st.info("缺少部门数据列")
    
    # 图表区域 - 第二行
    col_chart3, col_chart4 = st.columns(2)
    
    with col_chart3:
        st.markdown("#### 📉 每日高危工单趋势（来自原始数据）")
        # 使用complaints.csv的数据
        if not df_complaints.empty and 'complaint_date' in df_complaints.columns and 'priority' in df_complaints.columns:
            daily_data = df_complaints[df_complaints['complaint_date'].notna()].copy()
            if not daily_data.empty:
                daily_p0 = daily_data[daily_data['priority'].astype(str).str.startswith('P0')].groupby('complaint_date').size().reset_index(name='count')
                daily_all = daily_data.groupby('complaint_date').size().reset_index(name='total')
                daily_trend = daily_p0.merge(daily_all, on='complaint_date', how='outer').fillna(0)
                
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(x=daily_trend['complaint_date'], y=daily_trend['count'],
                                              mode='lines+markers', name='P0高危工单',
                                              line=dict(color='#dc2626', width=3)))
                fig_trend.add_trace(go.Bar(x=daily_trend['complaint_date'], y=daily_trend['total'],
                                          name='总工单量', marker_color='#93c5fd', opacity=0.6))
                fig_trend.update_layout(height=350, xaxis_title="日期", yaxis_title="工单数量")
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("暂无趋势数据")
        else:
            st.info("原始数据缺少日期或优先级列")
    
    with col_chart4:
        st.markdown("#### 🔤 TOP10 高频投诉关键词")
        if 'complaint_text' in df_filtered.columns:
            top_words = extract_keywords(df_filtered['complaint_text'], 10)
            if top_words:
                words_df = pd.DataFrame(top_words, columns=['关键词', '频次'])
                fig_word = px.bar(words_df, y='关键词', x='频次', orientation='h', color='频次')
                fig_word.update_layout(height=350, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_word, use_container_width=True)
    
    st.markdown("---")
    
    # 底部表格区域
    tab1, tab2 = st.tabs(["🚨 P0级紧急工单预警", "⚖️ AI vs 规则引擎分歧案例（需人工复核）"])
    
    with tab1:
        if 'effective_priority' in df_filtered.columns:
            p0_df = df_filtered[df_filtered['effective_priority'].astype(str).str.startswith('P0')].copy()
            if not p0_df.empty:
                display_cols = ['order_id', 'complaint_text', 'effective_root_cause', 'effective_priority', 'effective_dept']
                display_cols = [c for c in display_cols if c in p0_df.columns]
                st.dataframe(p0_df[display_cols].head(10), use_container_width=True, hide_index=True)
                if len(p0_df) > 10:
                    st.caption(f"显示前10条，共 {len(p0_df)} 条P0级工单")

                column_config = {
                    "order_id": st.column_config.TextColumn("订单号", width="medium", disabled=True),
                    "complaint_text": st.column_config.TextColumn("投诉内容", width="large", disabled=True),
                    "effective_root_cause": st.column_config.TextColumn("根因", width="medium", disabled=True),
                    "effective_priority": st.column_config.TextColumn("优先级", width="small", disabled=True),
                    "effective_dept": st.column_config.TextColumn("责任部门", width="medium", disabled=True)
                }
            else:
                st.success("✅ 当前筛选条件下无P0级高危工单")
    
    with tab2:
        if 'fully_consistent' in df_filtered.columns and 'correct_side' in df_filtered.columns:
            # 筛选分歧案例（不一致）且不是无效数据的
            discrepancy_df = df_filtered[
                (df_filtered['fully_consistent'] == False) & 
                (df_filtered['correct_side'] != '无效数据')
            ].copy()
            
            if not discrepancy_df.empty:
                st.markdown(f"**发现 {len(discrepancy_df)} 条分歧案例**（已剔除无效数据）")
                
                # 准备显示列：同时显示AI和规则引擎的对比
                base_cols = ['order_id', 'complaint_text']
                
                # 确保所有对比列都存在
                for col in ['ai_root_cause', 'rule_root_cause', 'ai_priority', 'rule_priority', 
                           'ai_department', 'rule_department']:
                    if col not in discrepancy_df.columns:
                        discrepancy_df[col] = 'N/A'
                
                # 构建显示列顺序
                display_cols = [
                    'order_id', 'complaint_text',
                    'ai_root_cause', 'rule_root_cause',
                    'ai_priority', 'rule_priority', 
                    'ai_department', 'rule_department',
                    'correct_side', 'confidence'
                ]
                display_cols = [c for c in display_cols if c in discrepancy_df.columns]
                
                # 配置列：只有correct_side可编辑，其他只读
                column_config = {
                    "order_id": st.column_config.TextColumn("订单号", width="medium", disabled=True),
                    "complaint_text": st.column_config.TextColumn("投诉内容", width="large", disabled=True),
                    "ai_root_cause": st.column_config.TextColumn("AI根因", width="medium", disabled=True),
                    "rule_root_cause": st.column_config.TextColumn("规则引擎根因", width="medium", disabled=True),
                    "ai_priority": st.column_config.TextColumn("AI优先级", width="small", disabled=True),
                    "rule_priority": st.column_config.TextColumn("规则引擎优先级", width="small", disabled=True),
                    "ai_department": st.column_config.TextColumn("AI部门", width="medium", disabled=True),
                    "rule_department": st.column_config.TextColumn("规则引擎部门", width="medium", disabled=True),
                    "correct_side": st.column_config.SelectboxColumn(
                        "判定正确方",
                        options=["AI", "规则引擎", "规则漏洞"],
                        help="选择判定正确的方：AI、规则引擎，或规则漏洞",
                        required=True
                    ),
                    "confidence": st.column_config.NumberColumn("AI置信度", format="%.2f", width="small", disabled=True)
                }
                
                # 使用data_editor，允许编辑correct_side
                edited_discrepancy = st.data_editor(
                    discrepancy_df[display_cols],
                    column_config=column_config,
                    use_container_width=True,
                    hide_index=True,
                    key="discrepancy_editor",
                    num_rows="fixed"
                )
                
                # 检测是否有修改
                if st.button("💾 保存判定修改并更新统计", type="primary"):
                    # 更新session_state中的数据
                    for idx, row in edited_discrepancy.iterrows():
                        order_id = row['order_id']
                        new_side = row['correct_side']
                        # 更新原始dataframe
                        st.session_state.df_edited.loc[
                            st.session_state.df_edited['order_id'] == order_id, 'correct_side'
                        ] = new_side
                    
                    st.success("✅ 已更新判定结果，统计数据已重新计算")
                    st.rerun()
                
                # 详细信息查看
                st.markdown("---")
                st.markdown("#### 📋 详细信息查看")
                
                selected_order = st.selectbox(
                    "选择订单ID查看原始数据详情",
                    options=discrepancy_df['order_id'].tolist(),
                    index=0 if len(discrepancy_df) > 0 else None
                )
                
                if selected_order and not df_complaints.empty:
                    with st.expander(f"🔍 订单 {selected_order} 完整原始数据", expanded=True):
                        original_data = df_complaints[df_complaints['order_id'] == selected_order]
                        if not original_data.empty:
                            # 两列布局：左原始数据，右对比信息
                            col_left, col_right = st.columns(2)
                            
                            with col_left:
                                st.markdown("**📄 原始数据（complaints.csv）：**")
                                st.dataframe(original_data.T, use_container_width=True)
                            
                            with col_right:
                                st.markdown("**⚖️ AI vs 规则引擎判定对比：**")
                                comp_row = discrepancy_df[discrepancy_df['order_id'] == selected_order].iloc[0]
                                comparison_data = {
                                    '维度': ['根因', '优先级', '责任部门'],
                                    'AI判定': [
                                        comp_row.get('ai_root_cause', 'N/A'),
                                        comp_row.get('ai_priority', 'N/A'),
                                        comp_row.get('ai_department', 'N/A')
                                    ],
                                    '规则引擎判定': [
                                        comp_row.get('rule_root_cause', 'N/A'),
                                        comp_row.get('rule_priority', 'N/A'),
                                        comp_row.get('rule_department', 'N/A')
                                    ]
                                }
                                comp_df = pd.DataFrame(comparison_data)
                                st.dataframe(comp_df, use_container_width=True, hide_index=True)
                                
                                st.markdown(f"**当前判定正确方：** `{comp_row.get('correct_side', 'N/A')}`")
                                st.markdown(f"**是否一致：** `{'是' if comp_row.get('fully_consistent') else '否'}`")
                                reason_text = comp_row.get('reason', '')
                                if pd.notna(reason_text) and reason_text != '' and reason_text != 'N/A':
                                    st.markdown(f"**原因：** `{reason_text}`")
                                else:
                                    st.markdown(f"**原因：** `未记录`")
                        else:
                            st.warning("未在complaints.csv中找到该订单原始数据")
                
                # 分歧统计
                ai_wins = len(discrepancy_df[discrepancy_df['correct_side'] == 'AI'])
                rule_wins = len(discrepancy_df[discrepancy_df['correct_side'] == '规则引擎'])
                gap_wins = len(discrepancy_df[discrepancy_df['correct_side'] == '规则漏洞'])
                
                col_diff1, col_diff2, col_diff3 = st.columns(3)
                col_diff1.metric("AI判定正确", f"{ai_wins} 条")
                col_diff2.metric("规则判定正确", f"{rule_wins} 条")
                col_diff3.metric("规则漏洞", f"{gap_wins} 条")
            else:
                st.success("✅ 无分歧案例，AI与规则引擎判定完全一致（或均为无效数据）")
    
    st.markdown("---")
    st.caption("© 2026 电商售后智能诊断系统 | Business Analyst 实战项目 | 数据仅供演示")

if __name__ == "__main__":
    main()