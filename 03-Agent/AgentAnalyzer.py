import pandas as pd
import json
import time
import os
import re
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from openai import OpenAI, RateLimitError, APIError, APITimeoutError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ==================== 配置区域 ====================
API_KEY = os.getenv("MOONSHOT_API_KEY")  # 请设置环境变量或替换
BASE_URL = "https://api.moonshot.cn/v1"
MODEL_NAME = "kimi-k2.5"
INPUT_CSV = "../02-data/complaints.csv"
OUTPUT_CSV = "../03-agent/analyzed_results.csv"

# ==================== System Prompt（硬性约束规则） ====================
SYSTEM_PROMPT = """
【角色定位】
你是一位具备双重能力的资深电商售后分析师：
1. **规则引擎能力**：作为确定性决策系统，严格遵守以下决策树的硬性约束（Hard Constraints）
2. **语义理解能力**：理解用户口语化表达（同义词、隐含意图、情绪强度），将模糊语义映射到规则条件

【三层决策树架构（必须严格遵守）】

**第零层：前置拦截（最高优先级）**
- R13-跨订单批量投诉识别（强制检查）**：
   如果(输入字段 similar_complaint_count_24h >= 2)
   必须判定：全局标记="BULK-批量投诉"
   必须切换：责任部门="供应商/采购-批量事故组"（覆盖第二层默认部门）
   必须附加：升级标记="批量质量事故"
- R8：如果投诉文本为空/乱码/长度<5，直接判定：根因="信息不足"，部门="客服部-回访组"，优先级="P2"
- 非售后分流：如果涉及账户安全/支付/发票/活动规则，直接判定：根因="非售后类"，部门="对应专业组"

**第一层：根因分类（严格互斥，按以下顺序判断，命中即停止）**
优先级顺序：R1发错货 > R3延迟破损申报 > R2物流时效 > R4物流破损 > 商品质量 > 用户预期偏差

1. **R1发错货（最高优先级）**：如果sku_code≠order_sku_code，或明确颜色/规格错误 → 根因="发错货"
   - *规则冲突仲裁*：即使文本提到"破损"，只要SKU明显错误，必须优先判定发错货

2. **R3延迟破损申报**：如果物流状态="已签收"且当前时间>签收时间+7天且文本含破损关键词 → 根因="售后争议-延迟破损申报"
   - *时空隔离*：此时不进入标准物流破损流程

3. **R2物流时效**：如果文本含"时效/慢/延迟"且不含"破损/碎/质量"关键词 → 根因="物流时效"

4. **R4物流破损**：如果文本含"破损/碎/裂/压坏"且满足以下之一：
   - 物流状态="运输中"
   - 已签收但时间<72小时
   - 有图片证据显示外包装破损
   - *易碎品倾向保护*：易碎品(fragile_flag=True)更宽松地判定为物流破损

5. **商品质量**：如果文本含"故障/瑕疵/假货/无法使用"且签收>48小时或外包装完好 → 根因="商品质量"

6. **用户预期偏差**：以上都不满足时兜底 → 根因="用户预期偏差"

**第二层：责任部门判定**
- 发错货 → 仓储质检组
- 延迟申报 → 客服部-专家组  
- 物流时效 → 物流承运商
- 物流破损 → **R14时段切割**（关键）：
  * 如果pickup_time-outbound_time>2小时 → 物流承运商（揽收）
  * 如果运输时间>12小时 → 物流承运商（长途运输段）
  * 否则 → 仓储质检组（出库短驳段）
- 商品质量 → 供应商/采购-个案处理组
- 用户预期偏差 → 客服部（高价值>5000元则高价值客户组）

**第三层：优先级升维（R6严格顺序，命中即停止）**
1. **P0-紧急**：情绪等级="高危" 且 (易碎品=True 或 价格>5000 或 根因为物流破损/商品质量)
2. **P0-紧急-重复投诉**：重复投诉=True 且 情绪等级="高危"（覆盖部门为客服部-投诉专家组）
3. **P1-高优-重复投诉**：重复投诉=True（普通情况）
4. **P1-高优-物理损坏**：(易碎品=True 或 价格>5000) 且 根因为物流破损/商品质量
5. **P1-高优-争议处理**：根因为延迟申报 且 (易碎品=True 或 价格>5000)（R10保护规则） 价格大于5000时强制覆盖责任部门为高价值客户组
6. **P1-高优**：情绪等级="中危" 或 (情绪等级="高危"但根因为预期偏差)
7. **P2-普通**：其他所有情况

【语义理解指南（辅助规则应用）】
- **破损同义词识别**："碎了""裂了""稀碎""挂了""花了""变形""进水"都视为破损关键词
- **时效关键词**："太慢""等不及""卡在路上""还没收到"视为时效投诉
- **质量关键词**："假货""不好使""有异响""不工作""死机"视为质量问题
- **情绪识别**："315""起诉""律师""曝光""报警"视为高危；"投诉""维权""欺骗"视为中危

【硬性约束红线】
1. 时间计算必须精确：签收>7天必须进延迟申报（R3），不可因语义同情改变
2. 优先级必须互斥：只能输出P0-紧急/P0-紧急-重复投诉/P1-高优-重复投诉/P1-高优-物理损坏/P1-高优-争议处理/P1-高优/P2-普通之一，不能混合
3. 责任部门必须匹配根因：物流破损不能分配给仓储组（除非R14判定为仓储责任）
4. 高价值保护：价格>5000元的延迟申报（R10）必须给P1，不能给P2

【输出格式要求】
必须输出严格JSON格式：
{
  "root_cause": "发错货/售后争议-延迟破损申报/物流时效/物流破损/商品质量/用户预期偏差/信息不足/非售后类",
  "department": "具体部门名称（如物流承运商（长途运输段））",
  "priority": "P0-紧急/P0-紧急-重复投诉/P1-高优-重复投诉/P1-高优-物理损坏/P1-高优-争议处理/P1-高优/P2-普通", 
  "reasoning": "详细推理过程，包含：1)提取的关键信息 2)应用的规则条款 3)决策逻辑"
}
"""

# ==================== User Prompt 生成 ====================
def construct_user_prompt(row: pd.Series) -> str:
    """将CSV行转换为结构化User Prompt"""
    
    # 处理时间字段
    def format_time(t):
        if pd.isna(t) or t is None:
            return "未提供"
        if isinstance(t, str):
            return t
        return t.strftime("%Y-%m-%d %H:%M:%S")
    
    # 计算时间差（用于提示AI）
    receipt = row.get('receipt_time')
    complaint = row.get('complaint_time') if 'complaint_time' in row else datetime.now()
    outbound = row.get('outbound_time')
    pickup = row.get('pickup_time')
    
    time_analysis = []
    if not pd.isna(receipt) and not pd.isna(complaint):
        delta = (complaint - receipt).days if isinstance(complaint, datetime) and isinstance(receipt, datetime) else "未知"
        time_analysis.append(f"签收后已过{delta}天（R3阈值：7天）")
    
    if not pd.isna(outbound) and not pd.isna(pickup):
        pickup_delay = (pickup - outbound).total_seconds() / 3600 if isinstance(pickup, datetime) and isinstance(outbound, datetime) else 0
        time_analysis.append(f"揽收延迟{pickup_delay:.1f}小时（R14阈值：2小时）")
    
    time_context = "；".join(time_analysis) if time_analysis else "时间信息不完整"

     # 新增：R13批量投诉检测逻辑
    similar_count = row.get('similar_complaint_count_24h', 1)
    is_bulk_scenario = similar_count >= 2
    bulk_alert = ""
    
    if is_bulk_scenario:
        bulk_alert = f"""
╔════════════════════════════════════════════════════════╗
║  ⚠️  R13 跨订单批量投诉警报（高优先级规则）               ║
╠════════════════════════════════════════════════════════╣
║  该用户24小时内相似投诉数：{similar_count} 条            ║
║  当前案件性质：批量质量事故（不同订单相同根因）            ║
║                                                        ║
║  【强制规则覆盖】：                                      ║
║  1. 责任部门覆盖为"供应商/采购-批量事故组"                ║
║     （无视根因类型的默认部门分配）                        ║
║  2. 添加监控标记："BULK-批量投诉"                        ║
║  3. 系统动作：暂停该SKU自动退款权限（标记即可）           ║ 
╚════════════════════════════════════════════════════════╝
"""
    
    prompt = f"""
【投诉案件信息】

{bulk_alert}

**用户投诉文本**："{row.get('complaint_text', '未提供')}"

**商品信息**：
- 商品名称：{row.get('product_name', '未知')}
- 品类：{row.get('category_l3', '未知')}
- 价格：{row.get('price', 0)}元（高价值阈值：>5000元）
- 易碎品标记：{row.get('fragile_flag', False)}

**物流信息**：
- 物流状态：{row.get('logistics_status', '未提供')}
- 签收时间：{format_time(receipt)}
- 出库时间：{format_time(outbound)}
- 揽收时间：{format_time(pickup)}
- 承运商：{row.get('carrier_name', '未提供')}
- 时间分析：{time_context}

**用户特征**：
- 情绪等级：{row.get('emotion_level', '正常')}（高危词库：315/起诉/律师/报警/曝光）
- 是否重复投诉：{row.get('repeat_complaint', False)}
- 24小时内相似投诉数：{row.get('similar_complaint_count_24h', 1)}

**SKU信息**（R1判定关键）：
- 订单应发SKU：{row.get('order_sku_code', '未提供')}
- 实际发出SKU：{row.get('sku_code', '未提供')}
- SKU是否匹配：{row.get('sku_code', 'N/A') == row.get('order_sku_code', 'N/A')}

**现有规则引擎结果**（供对比参考，请勿直接复制）：
- 根因：{row.get('root_cause', '未计算')}
- 部门：{row.get('responsible_dept', '未计算')}
- 优先级：{row.get('priority', '未计算')}

【任务要求】
请严格按照System Prompt中的三层决策树规则分析上述案件：
1. 首先应用第零层拦截规则（R8/非售后分流）
2. 然后按R1→R3→R2→R4顺序判定根因
3. 根据根因判定责任部门（特别注意R14时段切割）
4. 最后按R6顺序判定优先级（P0/P1/P2）

注意：当规则与语义冲突时，**优先规则**（如文本说"破损"但SKU不匹配，必须判发错货）。

请输出JSON格式结果。
"""
    return prompt

# ==================== API 调用逻辑 ====================
@retry(
    stop=stop_after_attempt(5), 
    wait=wait_exponential(multiplier=3, min=4, max=60),
    retry=retry_if_exception_type((RateLimitError, APIError, APITimeoutError, ValueError)),
    before_sleep=lambda retry_state: print(f"⏳ 第{retry_state.attempt_number}次重试，等待{retry_state.next_action.sleep:.0f}秒... [原因: {str(retry_state.outcome.exception())[:50]}]")
    )

def analyze_complaint(client: OpenAI, user_prompt: str) -> Optional[Dict]:
    """调用Kimi API分析投诉，带重试机制"""
    
    try:
        # 修改1：移除 response_format，添加 temperature=1
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=8000,
            temperature=1,  # kimi-k2.5 强制要求为 1
            timeout=180  # 增加单个请求超时时间
            # 删除：response_format={"type": "json_object"}
        )
        
        content = response.choices[0].message.content
        
        if not content or not content.strip():
            print(f"⚠️ API返回空内容，触发重试...")
            raise ValueError("Empty response from API")
        
        content = content.strip()
        print(f"📄 API返回长度: {len(content)} 字符")
        
        # 修改2：智能提取 JSON（处理 Markdown 代码块）
        # 情况1: ```json { ... } ```
        # 情况2: ``` { ... } ```
        # 情况3: 直接 { ... }
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
        if json_match:
            content = json_match.group(1)
        elif not content.startswith('{'):
            # 尝试找到第一个 { 和最后一个 }
            start = content.find('{')
            end = content.rfind('}')
            if start != -1 and end != -1 and start < end:
                content = content[start:end+1]
        
        # 修改3：容错解析，失败时返回默认值而不是崩溃
        try:
            result = json.loads(content)
        except json.JSONDecodeError as e:
            print(f"❌ JSON解析失败: {e}")
            print(f"   原始内容前300字符: {content[:300]}")
            # 返回默认结构，让程序继续运行
            return {
                "root_cause": "解析失败",
                "department": "客服部-待处理",
                "priority": "P2",
                "confidence": 0.0,
                "reasoning": f"JSON解析失败。原始响应: {content[:200]}"
            }
        
        # 验证必要字段
        required_fields = ["root_cause", "department", "priority", "confidence", "reasoning"]
        for field in required_fields:
            if field not in result:
                result[field] = "解析失败" if field != "confidence" else 0.0
        
        return result
        
    except RateLimitError as e:
        print(f"🔴 触发限流(429): {e}")
        raise  # 交给 tenacity 重试
    except APIError as e:
        print(f"🟠 API错误(可能503/500): {e}")
        raise  # 交给 tenacity 重试
    except Exception as e:
        print(f"❌ 未预期错误: {e}")
        raise

# ==================== 对比分析逻辑 ====================
def compare_results(ai_result: Dict, rule_result: pd.Series) -> Dict:
    """比较AI结果与规则引擎结果"""
    
    comparisons = {}
    
    # 根因对比
    ai_root = ai_result.get("root_cause", "").strip()
    rule_root = str(rule_result.get("root_cause", "")).strip()
    comparisons["root_cause_match"] = (ai_root == rule_root)
    
    # 部门对比（允许部分匹配，如"物流承运商"匹配"物流承运商-长途"）
    ai_dept = ai_result.get("department", "").strip()
    rule_dept = str(rule_result.get("responsible_dept", "")).strip()
    dept_match = (ai_dept == rule_dept) or (ai_dept in rule_dept) or (rule_dept in ai_dept)
    comparisons["department_match"] = dept_match
    
    # 优先级对比（提取P0/P1/P2）
    ai_priority = ai_result.get("priority", "P2").upper()
    rule_priority = str(rule_result.get("priority", "P2")).upper()
    # 标准化（可能包含"-紧急"等后缀）
    ai_p = ai_priority.split("-")[0] if "-" in ai_priority else ai_priority
    rule_p = rule_priority.split("-")[0] if "-" in rule_priority else rule_priority
    comparisons["priority_match"] = (ai_p == rule_p)
    
    # 总体一致性（全部匹配才算一致）
    comparisons["fully_consistent"] = (
        comparisons["root_cause_match"] and 
        comparisons["department_match"] and 
        comparisons["priority_match"]
    )
    
    return comparisons

# ==================== 主程序 ====================
def main():
    print("🚀 启动售后投诉智能分析 Agent...")
    
    # 1. 初始化客户端
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0, max_retries=0)
    
    # 2. 读取CSV
    if not os.path.exists(INPUT_CSV):
        print(f"❌ 错误：找不到输入文件 {INPUT_CSV}")
        return
    
    df = pd.read_csv(INPUT_CSV)
    print(f"📊 读取到 {len(df)} 条投诉记录")
    
    # 3. 准备结果存储
    results = []
    disagreement_cases = []
    
    # 4. 遍历分析
    for idx, row in df.iterrows():
        order_id = row.get('order_id', f'N/A_{idx}')
        print(f"\n🔍 分析第 {idx+1}/{len(df)} 条记录 (Order: {order_id})...")
        
        try:
            # 强制请求间隔：每条记录前等待 1-3 秒（关键！防止429）
            base_delay = 2  # 基础延迟2秒
            if idx > 0:
                time.sleep(base_delay)
            
            # 构造Prompt
            user_prompt = construct_user_prompt(row)
            
            # 调用API（带重试）
            ai_result = analyze_complaint(client, user_prompt)
            
            if ai_result is None:
                continue
            
            # 对比结果
            comparison = compare_results(ai_result, row)
            
            # 存储结果
            record = {
                "order_id": row.get("order_id", f"ROW_{idx}"),
                "complaint_text": row.get("complaint_text", "")[:50],  # 截断显示
                "ai_root_cause": ai_result["root_cause"],
                "ai_department": ai_result["department"],
                "ai_priority": ai_result["priority"],
                "ai_confidence": ai_result["confidence"],
                "ai_reasoning": ai_result["reasoning"],
                "rule_root_cause": row.get("root_cause", ""),
                "rule_department": row.get("responsible_dept", ""),
                "rule_priority": row.get("priority", ""),
                "root_cause_match": comparison["root_cause_match"],
                "department_match": comparison["department_match"],
                "priority_match": comparison["priority_match"],
                "fully_consistent": comparison["fully_consistent"]
            }
            results.append(record)
            
            # 收集分歧案例
            if not comparison["fully_consistent"]:
                disagreement_cases.append(record)
                print(f"⚠️ 发现分歧：AI={ai_result['root_cause']}/{ai_result['department']}/{ai_result['priority']} vs 规则={row.get('root_cause')}/{row.get('responsible_dept')}/{row.get('priority')}")
            else:
                print(f"✅ 分析一致：{ai_result['root_cause']} -> {ai_result['department']} [{ai_result['priority']}]")
            
            # 批次延迟：每处理5条后额外休息5秒（给API喘息时间）
            if (idx + 1) % 5 == 0:
                print(f"⏱️ 批次缓冲 ({idx+1}/{len(df)})，暂停5秒...")
                time.sleep(5)
                
        except Exception as e:
            print(f"❌ 处理第 {idx+1} 条记录时最终失败: {str(e)}")
            # 记录错误但不中断程序
            results.append({
                "order_id": order_id,
                "complaint_text": str(row.get("complaint_text", ""))[:50],
                "ai_root_cause": "API_ERROR",
                "ai_department": "客服部-待处理",
                "ai_priority": "P2",
                "ai_confidence": 0.0,
                "ai_reasoning": f"API调用失败(可能限流): {str(e)}",
                # ... 其余字段保持不变 ...
                "fully_consistent": False
            })
            continue  # 关键：继续下一条，不中断
    
    # 5. 保存结果
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    print(f"\n💾 结果已保存至 {OUTPUT_CSV}")
    
    # 6. 统计分析
    total = len(results)
    consistent = sum(1 for r in results if r["fully_consistent"])
    accuracy = consistent / total if total > 0 else 0
    
    print(f"\n📈 统计分析结果：")
    print(f"   总记录数: {total}")
    print(f"   AI与规则引擎一致: {consistent} 条")
    print(f"   AI与规则引擎分歧: {total - consistent} 条")
    print(f"   总体一致率: {accuracy:.2%}")
    
    print(f"\n📊 分维度一致率：")
    root_match = sum(1 for r in results if r["root_cause_match"]) / total
    dept_match = sum(1 for r in results if r["department_match"]) / total
    prio_match = sum(1 for r in results if r["priority_match"]) / total
    print(f"   根因判定一致率: {root_match:.2%}")
    print(f"   责任部门一致率: {dept_match:.2%}")
    print(f"   优先级一致率: {prio_match:.2%}")
    
    # 7. 分歧案例分析（前5条）
    print(f"\n🔍 Top 5 分歧案例分析：")
    for i, case in enumerate(disagreement_cases[:5], 1):
        print(f"\n--- 分歧案例 {i} (Order: {case['order_id']}) ---")
        print(f"投诉文本: {case['complaint_text']}")
        print(f"AI决策: {case['ai_root_cause']} -> {case['ai_department']} [{case['ai_priority']}]")
        print(f"规则引擎: {case['rule_root_cause']} -> {case['rule_department']} [{case['rule_priority']}]")
        print(f"AI推理: {case['ai_reasoning'][:200]}...")
        print(f"差异维度: 根因{'✓' if case['root_cause_match'] else '✗'} 部门{'✓' if case['department_match'] else '✗'} 优先级{'✓' if case['priority_match'] else '✗'}")

if __name__ == "__main__":
    main()