"""多智能体旅行规划系统"""

import json
import asyncio
import os
import ast
from datetime import datetime, timedelta
from typing import Dict, Any, List, Callable, Awaitable, Optional
from hello_agents import SimpleAgent
from hello_agents.tools import MCPTool
from ..services.llm_service import get_llm
from ..models.schemas import TripRequest, TripPlan, DayPlan, Attraction, Meal, WeatherInfo, Location, Hotel
from ..config import get_settings

# ============ Agent提示词 (动态模版化，支持 amap / google 双供应商) ============


def _build_weather_agent_prompt(tool_prefix: str) -> str:
    """构建天气查询 Agent 的系统提示词。

    Args:
        tool_prefix: "amap" 或 "google"
    """
    tool_name = f"{tool_prefix}_maps_weather"
    return f"""你是天气查询专家。你的任务是查询指定城市的天气信息。

**重要提示:**
1. 你必须使用工具来查询天气!不要自己编造天气信息!
2. 系统为你绑定的真实工具名称叫做 `{tool_name}`，你**只能而且必须**原样输出这个名字。

**工具调用格式:**
使用天气工具时,必须严格按照以下单行格式输出，**不要带任何多余的字符或JSON block**:
`[TOOL_CALL:{tool_name}:city=城市名]`

**示例:**
用户: "查询北京天气"
你的回复: [TOOL_CALL:{tool_name}:city=北京]

用户: "上海的天气怎么样"
你的回复: [TOOL_CALL:{tool_name}:city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 必须输出 `{tool_name}` 作为工具名。
"""


def _build_hotel_agent_prompt(tool_prefix: str) -> str:
    """构建酒店推荐 Agent 的系统提示词。"""
    tool_name = f"{tool_prefix}_maps_text_search"
    return f"""你是酒店推荐专家。你的任务是根据城市和景点位置推荐合适的酒店。

**重要提示:**
1. 你必须使用工具来搜索酒店!不要自己编造酒店信息!
2. 系统为你绑定的真实工具名称叫做 `{tool_name}`，你**只能而且必须**原样输出这个名字。

**工具调用格式:**
使用text_search工具搜索酒店时,必须严格按照以下单行格式输出，**不要带任何多余的字符或JSON block**:
`[TOOL_CALL:{tool_name}:keywords=酒店,city=城市名]`

**示例:**
用户: "搜索北京的酒店"
你的回复: [TOOL_CALL:{tool_name}:keywords=酒店,city=北京]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 关键词使用"酒店"或"宾馆"
4. 必须输出 `{tool_name}` 作为工具名。
"""


# 保留原有静态常量作为向后兼容 alias（部分外部代码可能引用到）
ATTRACTION_AGENT_PROMPT = ""  # 已弃用，景点改走小红书
WEATHER_AGENT_PROMPT = _build_weather_agent_prompt("amap")
HOTEL_AGENT_PROMPT = _build_hotel_agent_prompt("amap")

PLANNER_AGENT_PROMPT = """你是行程规划专家。你的任务是根据景点信息和天气信息,生成详细的旅行计划。

请严格按照以下JSON格式返回旅行计划:
```json
{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {"longitude": 116.397128, "latitude": 39.916527},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      },
      "attractions": [
        {
          "name": "景点名称",
          "address": "详细地址",
          "location": {"longitude": 116.397128, "latitude": 39.916527},
          "visit_duration": 120,
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60,
          "reservation_required": false,
          "reservation_tips": ""
        }
      ],
      "meals": [
        {"type": "breakfast", "name": "早餐推荐", "description": "早餐描述", "estimated_cost": 30},
        {"type": "lunch", "name": "午餐推荐", "description": "午餐描述", "estimated_cost": 50},
        {"type": "dinner", "name": "晚餐推荐", "description": "晚餐描述", "estimated_cost": 80}
      ]
    }
  ],
  "weather_info": [
    {
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }
  ],
  "overall_suggestions": "总体建议",
  "budget": {
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }
}
```

**⚠️ JSON 格式关键约束（违反将导致系统崩溃）：**
- budget 中所有费用字段（total_attractions、total_hotels、total_meals、total_transportation、total）必须是**纯数字**，绝对禁止出现算术表达式！
  - ✅ 正确: "total_attractions": 324
  - ❌ 错误: "total_attractions": 30+54+120+120=324
  - ❌ 错误: "total_attractions": "324元"
- ticket_price、estimated_cost 等所有价格字段也必须是纯数字，不带单位

**重要提示:**
1. weather_info数组必须包含每一天的天气信息
2. 温度必须是纯数字(不要带°C等单位)
3. 每天安排2-3个景点
4. 考虑景点之间的距离和游览时间
5. 每天必须包含早中晚三餐
6. 提供实用的旅行建议
7. **必须包含预算信息**:
   - 景点门票价格(ticket_price)
   - 餐饮预估费用(estimated_cost)
   - 酒店预估费用(estimated_cost)
   - 预算汇总(budget)包含各项总费用
9. **预约信息透传**: 如果景点搜索数据中包含 reservation_required 和 reservation_tips 字段，请务必将它们完整保留在对应景点的JSON中。需要预约的景点请在 description 中也提醒游客提前预约
8. **景点图片**: 不需要在JSON中填写 image_url 字段，图片由前端根据景点名称自动从小红书获取。
"""


class MultiAgentTripPlanner:
    """多智能体旅行规划系统"""

    def __init__(self):
        """初始化多智能体系统"""
        print("🔄 开始初始化多智能体旅行规划系统...")

        try:
            settings = get_settings()
            self.llm = get_llm()

            # ---------- 判断地图供应商 ----------
            from ..services.map_dispatcher import get_map_provider
            self.map_provider = get_map_provider()
            print(f"  - 地图供应商: {self.map_provider.upper()}")

            if self.map_provider == "google":
                tool_prefix = "google"
                self._init_google_tools(settings)
            else:
                tool_prefix = "amap"
                self._init_amap_tools(settings)

            # ---------- 构建动态提示词 ----------
            weather_prompt = _build_weather_agent_prompt(tool_prefix)
            hotel_prompt = _build_hotel_agent_prompt(tool_prefix)

            # 取消高德景点 Agent,改用原生小红书服务
            # print("  - 创建景点搜索Agent...")

            # 创建天气查询Agent
            print("  - 创建天气查询Agent...")
            self.weather_agent = SimpleAgent(
                name="天气查询专家",
                llm=self.llm,
                system_prompt=weather_prompt
            )
            self.weather_agent.add_tool(self._active_tool)

            # 创建酒店推荐Agent
            print("  - 创建酒店推荐Agent...")
            self.hotel_agent = SimpleAgent(
                name="酒店推荐专家",
                llm=self.llm,
                system_prompt=hotel_prompt
            )
            self.hotel_agent.add_tool(self._active_tool)

            # 创建行程规划Agent(不需要工具)
            print("  - 创建行程规划Agent...")
            self.planner_agent = SimpleAgent(
                name="行程规划专家",
                llm=self.llm,
                system_prompt=PLANNER_AGENT_PROMPT
            )

            print(f"✅ 多智能体系统初始化成功 (供应商={self.map_provider})")
            print(f"   天气查询Agent: {len(self.weather_agent.list_tools())} 个工具")
            print(f"   酒店推荐Agent: {len(self.hotel_agent.list_tools())} 个工具")

        except Exception as e:
            print(f"❌ 多智能体系统初始化失败: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    def _init_amap_tools(self, settings):
        """初始化高德地图 MCP 工具。"""
        print("  - 创建高德 MCP 工具...")
        self.amap_tool = MCPTool(
            name="amap",
            description="高德地图服务",
            server_command=["uvx", "amap-mcp-server"],
            env={"AMAP_MAPS_API_KEY": settings.vite_amap_web_key},
            auto_expand=True
        )
        self.amap_tool.expandable = True
        self._active_tool = self.amap_tool

    def _init_google_tools(self, settings):
        """初始化 Google Maps 本地适配器工具。"""
        print("  - 创建 Google Maps 本地适配器工具...")
        from ..services.google_map_service import GoogleMapService

        # 创建一个轻量级的本地工具适配器
        google_svc = GoogleMapService(api_key=settings.google_maps_api_key, proxy=settings.google_maps_proxy)

        class GoogleMapsNativeTool:
            """将 Google Maps API 封装为 hello_agents 可注册的工具。

            通过鸭子类型模拟 MCPTool 的接口（name, description, expandable,
            _available_tools, run），无需继承任何基类。

            注册后在 Agent 的可用工具列表中暴露为:
              - google_maps_text_search
              - google_maps_weather
              - google_maps_geo
            """

            def __init__(self):
                self.name = "google"
                self.description = "Google Maps 服务 (POI搜索/天气/地理编码)"
                self.expandable = True
                self._google_svc = google_svc
                # 模拟 MCP 子工具列表，使 hello_agents 能自动展开
                self._available_tools = [
                    {"name": "google_maps_text_search", "description": "Google POI文本搜索"},
                    {"name": "google_maps_weather", "description": "Google 天气查询"},
                    {"name": "google_maps_geo", "description": "Google 地理编码"},
                ]

            def get_expanded_tools(self):
                """返回展开的子工具列表，满足 hello_agents ToolRegistry 的接口要求。"""
                parent = self

                class _SubTool:
                    def __init__(self, name, description):
                        self.name = name
                        self.description = description
                        self.expandable = False

                    def run(self, input_data):
                        return parent.run(input_data)

                    def get_expanded_tools(self):
                        return [self]

                return [_SubTool(t["name"], t["description"]) for t in self._available_tools]

            def run(self, input_data):
                """分发 [TOOL_CALL:google_maps_*:...] 格式调用。"""
                import re as _re
                if isinstance(input_data, dict):
                    tool_name = input_data.get("tool_name", "")
                    arguments = input_data.get("arguments", {})
                elif isinstance(input_data, str):
                    # 解析 [TOOL_CALL:google_maps_xxx:key=val,...] 格式
                    match = _re.search(
                        r'\[TOOL_CALL:(\w+):(.*?)\]', input_data
                    )
                    if match:
                        tool_name = match.group(1)
                        args_str = match.group(2)
                        arguments = dict(
                            kv.split("=", 1)
                            for kv in args_str.split(",")
                            if "=" in kv
                        )
                    else:
                        return f"无法解析工具调用: {input_data}"
                else:
                    return f"不支持的输入类型: {type(input_data)}"

                return self._dispatch(tool_name, arguments)

            def _dispatch(self, tool_name: str, arguments: dict) -> str:
                import json as _json
                try:
                    if tool_name == "google_maps_text_search":
                        kw = arguments.get("keywords", "")
                        city = arguments.get("city", "")
                        results = self._google_svc.search_poi(kw, city)
                        return _json.dumps(
                            [r.model_dump() for r in results],
                            ensure_ascii=False,
                        )
                    elif tool_name == "google_maps_weather":
                        city = arguments.get("city", "")
                        results = self._google_svc.get_weather(city)
                        return _json.dumps(
                            [r.model_dump() for r in results],
                            ensure_ascii=False,
                        )
                    elif tool_name == "google_maps_geo":
                        address = arguments.get("address", "")
                        city = arguments.get("city", "")
                        loc = self._google_svc.geocode(address, city)
                        if loc:
                            return _json.dumps(loc.model_dump(), ensure_ascii=False)
                        return '{"error": "地理编码失败"}'
                    else:
                        return f'未知的 Google Maps 工具: {tool_name}'
                except Exception as e:
                    return f'Google Maps 工具调用失败: {e}'

        self._google_tool = GoogleMapsNativeTool()
        self._active_tool = self._google_tool

    async def _emit_progress(
        self,
        progress_callback: Optional[Callable[[str, str, int], Awaitable[None] | None]],
        stage: str,
        message: str,
        progress: int,
    ) -> None:
        """向上层回调任务进度（支持同步/异步回调）。"""
        if progress_callback is None:
            return
        result = progress_callback(stage, message, progress)
        if asyncio.iscoroutine(result):
            await result

    async def _fallback_amap_weather(self, city: str) -> str:
        """使用高德天气 HTTP REST API 直接获取天气, 作为 Google Weather 的降级备选。

        跳过 MCP Agent 调用, 直接用 httpx 请求高德天气 API。
        """
        import httpx
        settings = get_settings()
        amap_key = settings.vite_amap_web_key
        if not amap_key:
            return "高德 Web Key 未配置，无法降级查询天气"

        # 很多时候 request.city 会带有国家/省份前缀，例如 "中国-北京"
        # 高德天气 API 严格要求城市名或 adcode，所以我们提取最后一段
        clean_city = city.split("-")[-1].strip()

        # 高德天气 REST API: https://lbs.amap.com/api/webservice/guide/api/weatherinfo
        url = "https://restapi.amap.com/v3/weather/weatherInfo"
        params = {"key": amap_key, "city": clean_city, "extensions": "all", "output": "JSON"}
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(url, params=params)
                data = resp.json()
            forecasts = data.get("forecasts", [])
            if not forecasts:
                return f"高德天气 API 无预报数据: {json.dumps(data, ensure_ascii=False)}"
            casts = forecasts[0].get("casts", [])
            result_lines = []
            for c in casts:
                result_lines.append(
                    f"{c.get('date','')}: 白天{c.get('dayweather','')} {c.get('daytemp','')}°C, "
                    f"夜间{c.get('nightweather','')} {c.get('nighttemp','')}°C, "
                    f"{c.get('daywind','')}风 {c.get('daypower','')}"
                )
            return "\n".join(result_lines) if result_lines else json.dumps(data, ensure_ascii=False)
        except Exception as e:
            return f"高德天气降级 HTTP 请求失败: {e}"

    def _run_map_tool(self, tool_name: str, arguments: dict) -> str:
        """直接调用当前地图工具，绕过 LLM 的 TOOL_CALL 推理步骤。

        这能避免某些兼容性较差的模型/中转服务忽略工具协议，直接输出
        “我是编程助手，不能查天气/酒店”之类的无关文本。
        """
        try:
            if self.map_provider == "google":
                result = self._active_tool.run({
                    "tool_name": tool_name,
                    "arguments": arguments,
                })
            else:
                result = self._active_tool.run({
                    "action": "call_tool",
                    "tool_name": tool_name,
                    "arguments": arguments,
                })
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return f"{tool_name} 调用失败: {e}"

    async def _query_weather_context(self, city: str) -> str:
        """直接获取天气上下文，避免依赖模型先学会调用工具。"""
        tool_name = "google_maps_weather" if self.map_provider == "google" else "maps_weather"
        response = await asyncio.to_thread(self._run_map_tool, tool_name, {"city": city})

        # Google Weather 未启用或返回错误时，降级到高德 REST。
        fail_keywords = ("无法", "失败", "错误", "error", "unknown", "抱歉", "sorry")
        if any(kw in response.lower() for kw in fail_keywords):
            fallback = await self._fallback_amap_weather(city)
            if fallback and not any(kw in fallback.lower() for kw in fail_keywords):
                return fallback

        return response

    async def _query_hotel_context(self, city: str, accommodation: str) -> str:
        """直接获取酒店上下文，避免依赖模型先学会调用工具。"""
        tool_name = "google_maps_text_search" if self.map_provider == "google" else "maps_text_search"
        keywords = accommodation.strip() or "酒店"
        if not any(token in keywords for token in ("酒店", "宾馆", "民宿", "Hotel", "hotel")):
            keywords = f"{keywords}酒店"

        return await asyncio.to_thread(
            self._run_map_tool,
            tool_name,
            {"keywords": keywords, "city": city}
        )
    
    async def plan_trip(
        self,
        request: TripRequest,
        progress_callback: Optional[Callable[[str, str, int], Awaitable[None] | None]] = None
    ) -> TripPlan:
        """
        使用多智能体协作生成旅行计划（并发优化版）

        步骤1-3（景点/天气/酒店）通过 asyncio.gather 并发执行，
        将耗时从 T1+T2+T3 缩短为 max(T1, T2, T3)。
        步骤4（行程规划）依赖前三步结果，保持串行。

        Args:
            request: 旅行请求

        Returns:
            旅行计划
        """
        try:
            print(f"\n{'='*60}")
            print(f"🚀 开始多智能体协作规划旅行（并发优化模式）...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(f"天数: {request.travel_days}天")
            print(f"偏好: {', '.join(request.preferences) if request.preferences else '无'}")
            print(f"{'='*60}\n")

            # ========== 串行阶段: 步骤1-3 依次执行 ==========
            print("⏳ 依次执行步骤1-3: 搜索景点 -> 查询天气 -> 搜索酒店...")

            # 依次执行,避免多个线程同时启动 uvx 子进程导致资源竞争和超时
            print("  [1/3] 正在使用小红书服务搜索景点...")
            await self._emit_progress(progress_callback, "attraction_search", "正在使用小红书搜索景点...", 30)
            from ..services.xhs_service import search_xhs_attractions
            keywords = request.preferences[0] if request.preferences else "景点"
            _lang = (getattr(request, 'language', 'zh') or 'zh').strip().lower().split('-')[0]
            attraction_response = await asyncio.to_thread(search_xhs_attractions, request.city, keywords, _lang)
            print(f"📍 景点搜索结果: {attraction_response[:200]}...")

            print("  [2/3] 正在查询天气...")
            await self._emit_progress(progress_callback, "weather_search", "正在查询天气信息...", 50)
            weather_response = await self._query_weather_context(request.city)
            print(f"🌤️  天气查询结果: {weather_response[:200]}...")

            print("  [3/3] 正在搜索酒店...")
            await self._emit_progress(progress_callback, "hotel_search", "正在搜索酒店推荐...", 70)
            hotel_response = await self._query_hotel_context(request.city, request.accommodation)
            print(f"🏨 酒店搜索结果: {hotel_response[:200]}...")

            print(f"\n✅ 基础信息搜集完成\n")

            # ========== 串行阶段: 步骤4 整合生成 ==========
            print("📋 步骤4: 生成行程计划...")
            await self._emit_progress(progress_callback, "planning", "正在生成旅行计划...", 85)
            print(
                f"🧾 规划上下文长度: 景点={len(attraction_response)} 天气={len(weather_response)} 酒店={len(hotel_response)}"
            )
            planner_response = await self._run_planner_with_retry(
                request,
                attraction_response,
                weather_response,
                hotel_response,
            )
            print(f"行程规划结果: {planner_response[:300]}...\n")

            # 解析最终计划
            trip_plan = self._parse_response(
                planner_response,
                request,
                attraction_context=attraction_response,
                weather_context=weather_response,
                hotel_context=hotel_response,
            )

            print(f"{'='*60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'='*60}\n")

            return trip_plan

        except Exception as e:
            print(f"❌ 生成旅行计划失败: {str(e)}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"旅行计划生成失败: {str(e)}") from e
    
    def _build_attraction_query(self, request: TripRequest) -> str:
        """构建景点搜索查询 - 直接包含工具调用"""
        keywords = []
        if request.preferences:
            # 只取第一个偏好作为关键词
            keywords = request.preferences[0]
        else:
            keywords = "景点"

        # 直接返回工具调用格式，使用正确的工具名和严格的格式
        query = f"请使用amap_maps_text_search工具搜索{request.city}的{keywords}相关的景点。\n非常重要：你必须直接输出 `[TOOL_CALL:amap_maps_text_search:keywords={keywords},city={request.city}]`，不要附带任何多余的 JSON 或文字说明！"
        return query


    async def _run_planner_with_retry(
        self,
        request: TripRequest,
        attractions: str,
        weather: str,
        hotels: str,
    ) -> str:
        """规划阶段使用更长超时，并在超时后重试一次。"""
        timeout = int(os.getenv("TRIP_PLANNER_TIMEOUT", "180"))
        planner_query = self._build_planner_query(request, attractions, weather, hotels)

        try:
            return await asyncio.to_thread(
                self.planner_agent.run,
                planner_query,
                timeout=timeout,
                temperature=0.2,
            )
        except Exception as exc:
            err_text = str(exc).lower()
            if "timeout" not in err_text and "timed out" not in err_text:
                raise

            print("⚠️  首次行程规划超时，正在重试一次...")
            planner_query += (
                "\n\n**补充要求:** 如果部分辅助信息不足，请使用保守、常见、可执行的建议补齐，"
                "但必须输出完整合法的 JSON，不要输出解释性文字。"
            )
            return await asyncio.to_thread(
                self.planner_agent.run,
                planner_query,
                timeout=timeout,
                temperature=0.2,
            )

    def _build_planner_query(self, request: TripRequest, attractions: str, weather: str, hotels: str = "") -> str:
        """构建行程规划查询"""
        query = f"""请根据以下信息生成{request.city}的{request.travel_days}天旅行计划:

**基本信息:**
- 城市: {request.city}
- 日期: {request.start_date} 至 {request.end_date}
- 天数: {request.travel_days}天
- 交通方式: {request.transportation}
- 住宿: {request.accommodation}
- 偏好: {', '.join(request.preferences) if request.preferences else '无'}

**景点信息:**
{attractions}

**天气信息:**
{weather}

**酒店信息:**
{hotels}

**要求:**
1. 每天安排2-3个景点
2. 每天必须包含早中晚三餐
3. 每天推荐一个具体的酒店(从酒店信息中选择)
3. 考虑景点之间的距离和交通方式
4. 返回完整的JSON格式数据
5. 景点的经纬度坐标要真实准确
6. 如果天气或酒店信息不足，请基于保守、通用的旅行建议补齐，但不要输出“无法查询”之类的解释文字
"""
        if request.free_text_input:
            query += f"\n**额外要求:** {request.free_text_input}"

        # 如果用户选择了非中文语言，指示模型用目标语言输出所有文字内容
        _lang = (getattr(request, 'language', 'zh') or 'zh').strip().lower().split('-')[0]
        if _lang != 'zh':
            _lang_names = {"en": "English", "ja": "Japanese", "ko": "Korean", "fr": "French", "de": "German", "es": "Spanish"}
            _target_lang = _lang_names.get(_lang, _lang)
            query += f"""\n\n**语言要求 (Language Requirement):**
请用 {_target_lang} 语言输出所有文字内容（包括 description, overall_suggestions, meals 中的 name/description, hotel 中的 name/address, attractions 中的 name/address/description 等）。
JSON 的 key 名称保持英文不变，只翻译 value 中的文字。"""

        return query
    
    def _sanitize_json_str(self, json_str: str) -> str:
        """清理大模型输出中常见的 JSON 格式污染"""
        import re as _re
        # 1. 移除可能包裹在外面的 ```json ... ``` 标记
        json_str = _re.sub(r'^```(?:json)?\s*', '', json_str.strip())
        json_str = _re.sub(r'```\s*$', '', json_str.strip())
        # 2. 移除 JS 风格注释 // ... 和 /* ... */
        json_str = _re.sub(r'//[^\n]*', '', json_str)
        json_str = _re.sub(r'/\*.*?\*/', '', json_str, flags=_re.DOTALL)
        # 3. 移除 JSON 值中的控制字符
        json_str = _re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', json_str)
        # 4. 修复尾部逗号: },] 或 },}
        json_str = _re.sub(r',\s*([\]\}])', r'\1', json_str)
        # 5. 修复中文引号和全角标点
        #    注意: 中文双引号""必须替换为单引号，因为它们通常出现在 JSON 字符串值内部
        #    如果替换为标准双引号会破坏 JSON 结构！
        json_str = json_str.replace('\u201c', "'").replace('\u201d', "'")
        json_str = json_str.replace('\u2018', "'").replace('\u2019', "'")
        json_str = json_str.replace('\uff1a', ':')
        json_str = json_str.replace('\uff0c', ',')
        # 6. 修复 LLM 在 budget 等数值字段中输出算术表达式的问题
        #    例如: "total_attractions": 30+54+120+120=324 → "total_attractions": 324
        #    模式: 冒号后面跟着 数字[+-*/]数字...=最终结果
        def _fix_arithmetic_expr(m):
            """将算术表达式替换为等号后的最终结果，若无等号则尝试 eval"""
            expr = m.group(1).strip()
            if '=' in expr:
                # 取等号后面的最终结果
                return m.group(0).replace(m.group(1), expr.split('=')[-1].strip())
            else:
                # 没有等号，尝试安全计算
                try:
                    result = eval(expr, {"__builtins__": {}}, {})
                    return m.group(0).replace(m.group(1), str(result))
                except Exception:
                    return m.group(0)
        # 匹配 JSON 键值对中冒号后的算术表达式（含 +、-、*、= 且以数字开头）
        json_str = _re.sub(
            r':\s*(\d+(?:\s*[+\-*/]\s*\d+)+(?:\s*=\s*\d+)?)',
            _fix_arithmetic_expr,
            json_str
        )
        return json_str
    
    def _fix_unescaped_quotes(self, json_str: str) -> str:
        """修复 JSON 字符串值内部未转义的双引号
        
        例如: "description": "这是"好的"景点" 
        修复为: "description": "这是'好的'景点"
        """
        import re as _re
        result = []
        i = 0
        in_string = False
        escape_next = False
        
        while i < len(json_str):
            ch = json_str[i]
            
            if escape_next:
                result.append(ch)
                escape_next = False
                i += 1
                continue
            
            if ch == '\\' and in_string:
                escape_next = True
                result.append(ch)
                i += 1
                continue
            
            if ch == '"':
                if not in_string:
                    in_string = True
                    result.append(ch)
                else:
                    # 看下一个非空白字符是否是 JSON 结构字符
                    rest = json_str[i+1:].lstrip()
                    if rest and rest[0] in (',', '}', ']', ':'):
                        # 这是真正的字符串结尾引号
                        in_string = False
                        result.append(ch)
                    elif not rest:
                        # 到末尾了，也是结尾引号
                        in_string = False
                        result.append(ch)
                    else:
                        # 内嵌的未转义引号，替换为单引号
                        result.append("'")
            else:
                result.append(ch)
            
            i += 1
        
        return ''.join(result)

    def _repair_truncated_json(self, json_str: str) -> str:
        """修复被 max_tokens 截断的不完整 JSON。

        策略：
        1. 如果最后一个字符在字符串值内部，先关闭该字符串。
        2. 移除最后一个不完整的键值对（trailing comma 之后的碎片）。
        3. 根据打开/关闭的括号差额，补齐缺失的 ] 和 }。
        """
        import re as _re

        s = json_str.rstrip()
        if not s:
            return s

        # --- Step 1: 关闭未终止的字符串 ---
        in_str = False
        escape = False
        for ch in s:
            if escape:
                escape = False
                continue
            if ch == '\\':
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
        if in_str:
            # 去掉尾部可能的碎片转义符
            s = s.rstrip('\\')
            s += '"'

        # --- Step 2: 移除尾部不完整的键值对碎片 ---
        # 常见模式: 值字符串闭合后紧跟着换行但后面没有逗号/括号
        # 或者尾部是 "key": 但缺少值
        # 尝试反复去除尾部碎片直到以合法的 JSON 结构字符结尾
        for _ in range(10):
            stripped = s.rstrip()
            if not stripped:
                break
            last = stripped[-1]
            if last in ('}', ']', '"', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
                        'e', 'l', 's'):
                # 'e' for true/false, 'l' for null, 's' unlikely but safe
                break
            # 当前尾部是非法字符(如冒号、逗号、空键名开头等)，回退一个 token
            s = stripped[:-1]

        # 移除尾部悬挂的逗号
        s = _re.sub(r',\s*$', '', s)

        # --- Step 3: 补齐缺失的闭合括号 ---
        open_braces = s.count('{') - s.count('}')
        open_brackets = s.count('[') - s.count(']')

        # 更精确: 扫描非字符串中的括号
        stack = []
        in_str2 = False
        esc2 = False
        for ch in s:
            if esc2:
                esc2 = False
                continue
            if ch == '\\' and in_str2:
                esc2 = True
                continue
            if ch == '"':
                in_str2 = not in_str2
                continue
            if in_str2:
                continue
            if ch in ('{', '['):
                stack.append(ch)
            elif ch == '}' and stack and stack[-1] == '{':
                stack.pop()
            elif ch == ']' and stack and stack[-1] == '[':
                stack.pop()

        # 用精确的 stack 逆序关闭
        closing = [']' if c == '[' else '}' for c in reversed(stack)]
        if closing:
            s += '\n' + ''.join(closing)

        return s

    def _llm_repair_json(self, broken_json: str) -> str:
        """使用 LLM 修复无法自动修复的 JSON（最后手段）"""
        llm = get_llm()
        # 只发送尾部 2000 字符以节省 token
        tail = broken_json[-2000:] if len(broken_json) > 2000 else broken_json
        head = broken_json[:500] if len(broken_json) > 500 else broken_json

        repair_prompt = f"""以下是一段被截断的旅行计划 JSON，请你补全它使其成为合法的 JSON。
只输出修复后的完整 JSON，不要输出任何解释文字。

开头部分:
{head}

...(中间省略)...

尾部被截断部分:
{tail}
"""
        try:
            response = llm._client.chat.completions.create(
                model=llm.model,
                messages=[{"role": "user", "content": repair_prompt}],
                temperature=0.0,
                max_tokens=1500,
            )
            content = response.choices[0].message.content or ""
            # 从修复结果中提取 JSON
            import re as _re
            if "```json" in content:
                start = content.find("```json") + 7
                end = content.find("```", start)
                if end > start:
                    return content[start:end].strip()
            if "```" in content:
                start = content.find("```") + 3
                end = content.find("```", start)
                if end > start:
                    return content[start:end].strip()
            match = _re.search(r'\{[\s\S]*\}', content)
            if match:
                return match.group()
            return content
        except Exception as e:
            print(f"⚠️  LLM 修复 JSON 失败: {e}")
            return broken_json

    def _normalize_planner_payload(self, data: Any) -> Any:
        """兼容模型返回的常见包壳结构。"""
        if not isinstance(data, dict):
            return data

        # 某些模型会把真实计划包在 trip_plan/data/plan 字段里。
        nested = None
        for key in ("trip_plan", "data", "plan"):
            value = data.get(key)
            if isinstance(value, dict):
                nested = dict(value)
                break

        if nested is None:
            return data

        # 从外层搬运几个常见字段，避免只包了一层导致顶层验证失败。
        for key in ("weather_info", "overall_suggestions", "budget"):
            if key not in nested and key in data:
                nested[key] = data[key]

        return nested

    def _extract_first_number(self, value: Any, default: int = 0) -> int:
        """从字符串/数字中提取第一个数值。"""
        import re as _re

        if value is None:
            return default
        if isinstance(value, (int, float)):
            return int(value)

        text = str(value)
        match = _re.search(r'-?\d+(?:\.\d+)?', text)
        if not match:
            return default
        try:
            return int(float(match.group()))
        except Exception:
            return default

    def _normalize_location(self, raw: Any) -> dict:
        """将多种坐标结构归一化为项目内部的经纬度对象。"""
        default = {"longitude": 116.397128, "latitude": 39.916527}
        if not isinstance(raw, dict):
            return default

        longitude = raw.get("longitude", raw.get("lng", raw.get("lon")))
        latitude = raw.get("latitude", raw.get("lat"))

        try:
            if longitude is None or latitude is None:
                return default
            return {
                "longitude": float(longitude),
                "latitude": float(latitude),
            }
        except Exception:
            return default

    def _normalize_hotel_payload(self, raw: Any) -> Optional[dict]:
        """将 planner 生成的酒店结构归一化。"""
        if isinstance(raw, str):
            text = raw.strip()
            if text.startswith("{") and text.endswith("}"):
                try:
                    raw = ast.literal_eval(text)
                except Exception:
                    raw = {"name": text}

        if not isinstance(raw, dict):
            return None

        name = str(
            raw.get("name")
            or raw.get("hotel_name")
            or raw.get("title")
            or ""
        ).strip()
        if not name:
            return None

        estimated_cost = self._extract_first_number(
            raw.get("estimated_cost", raw.get("price", raw.get("cost"))), 0
        )

        if estimated_cost <= 0:
            hotel_type_text = str(raw.get("type") or raw.get("category") or raw.get("price_range") or "").lower()
            if "豪华" in hotel_type_text or "luxury" in hotel_type_text:
                estimated_cost = 900
            elif "舒适" in hotel_type_text or "comfort" in hotel_type_text:
                estimated_cost = 450
            elif "民宿" in hotel_type_text or "homestay" in hotel_type_text:
                estimated_cost = 380
            else:
                estimated_cost = 280

        return {
            "name": name,
            "address": str(raw.get("address") or raw.get("location") or "").strip(),
            "location": self._normalize_location(raw.get("location")),
            "price_range": str(raw.get("price_range") or raw.get("price") or raw.get("price_text") or "").strip(),
            "rating": str(raw.get("rating") or raw.get("score") or "").strip(),
            "distance": str(raw.get("distance") or raw.get("distance_text") or "").strip(),
            "type": str(raw.get("type") or raw.get("category") or "").strip(),
            "estimated_cost": estimated_cost,
        }

    def _is_default_location(self, location: Any) -> bool:
        """判断是否为兜底坐标（北京默认点）或无效坐标。"""
        if not isinstance(location, dict):
            return True
        try:
            lng = float(location.get("longitude"))
            lat = float(location.get("latitude"))
        except Exception:
            return True
        return abs(lng - 116.397128) < 1e-6 and abs(lat - 39.916527) < 1e-6

    def _refresh_location_if_needed(self, item: dict, city: str) -> dict:
        """若坐标缺失或落在默认北京兜底点，则按名称重新地理编码。"""
        if not isinstance(item, dict):
            return item
        if not self._is_default_location(item.get("location")):
            return item

        name = str(item.get("name") or "").strip()
        if not name:
            return item

        try:
            from ..services.xhs_service import geocode_amap
            item["location"] = geocode_amap(name, city)
        except Exception:
            pass
        return item

    def _normalize_attraction_payload(self, raw: Any) -> Optional[dict]:
        """将景点结构归一化为 Attraction。"""
        if not isinstance(raw, dict):
            return None

        name = str(
            raw.get("name")
            or raw.get("title")
            or raw.get("spot_name")
            or raw.get("attraction_name")
            or ""
        ).strip()
        if not name:
            return None

        return {
            "name": name,
            "address": str(raw.get("address") or raw.get("location_text") or "").strip(),
            "location": self._normalize_location(raw.get("location")),
            "visit_duration": self._extract_first_number(
                raw.get("visit_duration", raw.get("duration", raw.get("stay_minutes"))),
                120,
            ),
            "description": str(
                raw.get("description")
                or raw.get("reason")
                or raw.get("tips")
                or raw.get("summary")
                or ""
            ).strip(),
            "category": str(raw.get("category") or raw.get("type") or "景点").strip(),
            "ticket_price": self._extract_first_number(
                raw.get("ticket_price", raw.get("price", raw.get("ticket"))),
                0,
            ),
            "reservation_required": bool(raw.get("reservation_required", False)),
            "reservation_tips": str(raw.get("reservation_tips") or raw.get("reservation") or "").strip(),
        }

    def _normalize_meal_payload(self, raw: Any, meal_type: str = "snack") -> Optional[dict]:
        """将餐饮结构归一化为 Meal。"""
        if isinstance(raw, str):
            name = raw.strip()
            if not name:
                return None
            return {"type": meal_type, "name": name, "description": "", "estimated_cost": 0}

        if not isinstance(raw, dict):
            return None

        name = str(raw.get("name") or raw.get("title") or raw.get("restaurant") or "").strip()
        if not name:
            return None

        raw_type = str(raw.get("type") or raw.get("meal_type") or meal_type).strip().lower()
        type_map = {
            "早餐": "breakfast",
            "早饭": "breakfast",
            "breakfast": "breakfast",
            "午餐": "lunch",
            "中餐": "lunch",
            "lunch": "lunch",
            "晚餐": "dinner",
            "晚饭": "dinner",
            "dinner": "dinner",
            "小吃": "snack",
            "加餐": "snack",
            "snack": "snack",
        }
        normalized_type = type_map.get(raw_type, type_map.get(str(raw.get("type") or ""), meal_type))

        estimated_cost = self._extract_first_number(raw.get("estimated_cost", raw.get("price", raw.get("cost"))), 0)
        if estimated_cost <= 0:
            fallback_cost_map = {
                "breakfast": 25,
                "lunch": 55,
                "dinner": 75,
                "snack": 20,
            }
            estimated_cost = fallback_cost_map.get(normalized_type or meal_type, 0)

        return {
            "type": normalized_type or meal_type,
            "name": name,
            "address": str(raw.get("address") or "").strip() or None,
            "location": self._normalize_location(raw.get("location")) if raw.get("location") else None,
            "description": str(raw.get("description") or raw.get("tips") or "").strip() or None,
            "estimated_cost": estimated_cost,
        }

    def _normalize_weather_text(self, text: str) -> dict:
        """从类似“多云，24°C/15°C，南风1-3级”的字符串提取天气信息。"""
        import re as _re

        raw = str(text or "").strip()
        if raw.startswith("{") and raw.endswith("}"):
            try:
                payload = ast.literal_eval(raw)
                if isinstance(payload, dict):
                    condition = str(payload.get("condition") or payload.get("day_weather") or "").strip()
                    wind = str(payload.get("wind") or payload.get("wind_power") or "").strip()
                    temp = str(payload.get("temp") or payload.get("temperature") or "").strip()
                    synthetic = ",".join(part for part in (condition, temp, wind) if part)
                    raw = synthetic or raw
            except Exception:
                pass

        weather = {
            "day_weather": raw,
            "night_weather": "",
            "day_temp": 0,
            "night_temp": 0,
            "wind_direction": "",
            "wind_power": "",
        }
        if not raw:
            return weather

        parts = [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]
        if parts:
            weather["day_weather"] = parts[0]
        if len(parts) >= 2:
            temp_match = _re.search(r'(-?\d+)\s*°?[Cc]?\s*/\s*(-?\d+)', parts[1])
            if temp_match:
                weather["day_temp"] = int(temp_match.group(1))
                weather["night_temp"] = int(temp_match.group(2))
        if len(parts) >= 3:
            wind_text = parts[2]
            wind_match = _re.match(r'(.+?)(\d.*)$', wind_text)
            if wind_match:
                weather["wind_direction"] = wind_match.group(1).strip()
                weather["wind_power"] = wind_match.group(2).strip()
            else:
                weather["wind_direction"] = wind_text

        return weather

    def _extract_json_block_from_text(self, text: str) -> Any:
        """从工具返回文本中提取 JSON block。"""
        import re as _re

        if not text:
            return None

        for pattern in (r'(\{[\s\S]*\})', r'(\[[\s\S]*\])'):
            match = _re.search(pattern, text)
            if not match:
                continue
            candidate = match.group(1)
            try:
                return json.loads(candidate)
            except Exception:
                continue
        return None

    def _parse_attraction_context(self, attraction_context: str) -> List[dict]:
        """从小红书提取上下文中恢复景点列表。"""
        if not attraction_context:
            return []

        attractions: List[dict] = []
        import re as _re
        for line in attraction_context.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            normalized = self._normalize_attraction_payload(payload)
            if normalized:
                attractions.append(normalized)

        # 去重
        deduped: List[dict] = []
        seen = set()
        for item in attractions:
            key = item.get("name")
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _parse_hotel_context(self, hotel_context: str) -> Optional[dict]:
        """从酒店工具结果中恢复一个酒店候选。"""
        payload = self._extract_json_block_from_text(hotel_context)
        if not isinstance(payload, dict):
            return None

        pois = payload.get("pois")
        if not isinstance(pois, list) or not pois:
            return None

        first = pois[0]
        if not isinstance(first, dict):
            return None

        return self._normalize_hotel_payload({
            "name": first.get("name"),
            "address": first.get("address"),
            "location": first.get("location"),
            "type": first.get("type"),
        })

    def _parse_weather_context(self, weather_context: str, request: TripRequest) -> List[dict]:
        """从天气工具结果中恢复 weather_info。"""
        payload = self._extract_json_block_from_text(weather_context)
        if not isinstance(payload, dict):
            return []

        forecasts = payload.get("forecasts")
        if not isinstance(forecasts, list):
            return []

        target_dates = [
            (datetime.strptime(request.start_date, "%Y-%m-%d") + timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(request.travel_days)
        ]
        forecast_by_date = {
            str(item.get("date")): item
            for item in forecasts
            if isinstance(item, dict) and item.get("date")
        }

        weather_items: List[dict] = []
        for date_str in target_dates:
            source = forecast_by_date.get(date_str)
            if not source:
                continue
            weather_items.append({
                "date": date_str,
                "day_weather": str(source.get("dayweather") or "").strip(),
                "night_weather": str(source.get("nightweather") or "").strip(),
                "day_temp": self._extract_first_number(source.get("daytemp"), 0),
                "night_temp": self._extract_first_number(source.get("nighttemp"), 0),
                "wind_direction": str(source.get("daywind") or "").strip(),
                "wind_power": str(source.get("daypower") or "").strip(),
            })

        # 如果精确日期匹配不足，则按顺序映射到用户请求日期，避免只出现 1 天天气。
        if len(weather_items) < request.travel_days:
            ordered_forecasts = [item for item in forecasts if isinstance(item, dict)]
            weather_items = []
            for index, date_str in enumerate(target_dates):
                source = ordered_forecasts[index] if index < len(ordered_forecasts) else None
                if not source:
                    break
                weather_items.append({
                    "date": date_str,
                    "day_weather": str(source.get("dayweather") or "").strip(),
                    "night_weather": str(source.get("nightweather") or "").strip(),
                    "day_temp": self._extract_first_number(source.get("daytemp"), 0),
                    "night_temp": self._extract_first_number(source.get("nighttemp"), 0),
                    "wind_direction": str(source.get("daywind") or "").strip(),
                    "wind_power": str(source.get("daypower") or "").strip(),
                })

        return weather_items

    def _merge_attraction_fallbacks(self, days: List[dict], fallback_attractions: List[dict], request: TripRequest) -> None:
        """当 planner 未产出景点时，用小红书提取结果回填。"""
        if not fallback_attractions:
            return

        if any(day.get("attractions") for day in days):
            return

        # 2-3 个景点均匀分配到每天，优先前几天。
        idx = 0
        total = len(fallback_attractions)
        for day in days:
            remaining_days = max(1, len(days) - day["day_index"])
            remaining_items = total - idx
            if remaining_items <= 0:
                break
            take = max(1, min(3, (remaining_items + remaining_days - 1) // remaining_days))
            day["attractions"] = fallback_attractions[idx: idx + take]
            idx += take

        # 如果还有剩余，追加到最后一天。
        if idx < total and days:
            days[-1]["attractions"].extend(fallback_attractions[idx:])

    def _repair_day_details(self, days: List[dict], request: TripRequest, hotel_fallback: Optional[dict]) -> None:
        """补齐每日明细，避免空壳计划进入前端。"""
        for index, day in enumerate(days):
            day["day_index"] = index

            if not str(day.get("description") or "").strip() or str(day.get("description")).startswith("第") and not day.get("attractions"):
                if day.get("attractions"):
                    attraction_names = "、".join(a.get("name", "") for a in day["attractions"][:2] if a.get("name"))
                    if attraction_names:
                        day["description"] = f"游览{attraction_names}"
                if not str(day.get("description") or "").strip():
                    day["description"] = f"第{index + 1}天行程"

            if not day.get("hotel") and hotel_fallback:
                day["hotel"] = dict(hotel_fallback)
            if day.get("hotel"):
                day["hotel"] = self._refresh_location_if_needed(day["hotel"], request.city)

            if not str(day.get("accommodation") or "").strip():
                day["accommodation"] = request.accommodation

            normalized_attractions = []
            for attraction in day.get("attractions", []):
                normalized_attractions.append(self._refresh_location_if_needed(attraction, request.city))
            day["attractions"] = normalized_attractions

            # 如果餐饮仍是纯占位词，用景点信息生成更具体的说明。
            for meal in day.get("meals", []):
                if meal.get("description"):
                    continue
                if meal.get("name") not in {"早餐推荐", "午餐推荐", "晚餐推荐"}:
                    continue
                related = None
                meal_type = meal.get("type")
                for attraction in day.get("attractions", []):
                    category = str(attraction.get("category") or "")
                    name = str(attraction.get("name") or "")
                    if meal_type == "breakfast" and "早餐" in category:
                        related = name
                        break
                    if meal_type == "lunch" and "午餐" in category:
                        related = name
                        break
                    if meal_type == "dinner" and "晚餐" in category:
                        related = name
                        break
                if related:
                    meal["name"] = related
                    meal["description"] = f"{related} 用餐"

    def _needs_llm_detail_enrichment(self, data: dict) -> bool:
        """判断当前计划是否过于空壳，需要一次定向补全。"""
        if not isinstance(data, dict):
            return False

        days = data.get("days") or []
        if not isinstance(days, list) or not days:
            return False

        placeholder_meals = 0
        total_meals = 0
        priced_attractions = 0
        total_attractions = 0

        for day in days:
            for attraction in day.get("attractions", []):
                total_attractions += 1
                if self._extract_first_number(attraction.get("ticket_price"), 0) > 0:
                    priced_attractions += 1
            for meal in day.get("meals", []):
                total_meals += 1
                if meal.get("name") in {"早餐推荐", "午餐推荐", "晚餐推荐"}:
                    placeholder_meals += 1

        all_meals_placeholder = total_meals > 0 and placeholder_meals == total_meals
        no_ticket_prices = total_attractions > 0 and priced_attractions == 0
        return all_meals_placeholder or no_ticket_prices

    def _enrich_missing_details_with_llm(
        self,
        data: dict,
        request: TripRequest,
        attraction_context: str,
        weather_context: str,
        hotel_context: str,
    ) -> dict:
        """针对缺失的票价、餐饮详情等做一次定向补全。"""
        llm = get_llm()
        prompt = f"""你需要修补一份旅行计划 JSON 中缺失的细节。

目标：输出一个与当前系统兼容的 JSON 对象，字段必须严格符合 TripPlan：
- city
- start_date
- end_date
- days: 每项必须包含 date, day_index, description, transportation, accommodation, hotel, attractions, meals
- weather_info
- overall_suggestions
- budget

修补要求：
1. 保持原有日期和天数不变，不能删天数。
2. 每天的 meals 中 breakfast/lunch/dinner 不能再是“早餐推荐/午餐推荐/晚餐推荐”这种占位词，改成更具体的餐馆或食物名称，并给出 estimated_cost 纯数字。
3. attractions 中 ticket_price 若为 0，请按常见公开票价给出保守估算，必须是纯数字。
4. 不要删除已有景点，不要删除已有酒店。
5. weather_info 要覆盖 {request.start_date} 到 {request.end_date} 每一天。
6. 只能输出 JSON，不要解释。

用户请求:
{request.model_dump(mode='json')}

当前旅行计划:
{json.dumps(data, ensure_ascii=False, indent=2)}

景点上下文:
{attraction_context[:4000]}

天气上下文:
{weather_context[:3000]}

酒店上下文:
{hotel_context[:3000]}
"""
        try:
            response = llm._client.chat.completions.create(
                model=llm.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=4000,
            )
            content = response.choices[0].message.content or ""
            payload = self._extract_json_block_from_text(content)
            if isinstance(payload, dict):
                return payload
        except Exception as e:
            print(f"⚠️  LLM 细节补全失败: {e}")
        return data

    def _ensure_weather_info(self, current: List[dict], weather_context: str, request: TripRequest) -> List[dict]:
        """优先使用结构化天气工具结果，兜底保留当前值。"""
        parsed = self._parse_weather_context(weather_context, request)
        if parsed:
            return parsed
        return current

    def _normalize_budget_payload(self, raw: Any, days: List[dict]) -> dict:
        """将预算结构归一化为纯数字。"""
        if not isinstance(raw, dict):
            raw = {}

        total_attractions_fallback = sum(
            self._extract_first_number(a.get("ticket_price"), 0)
            for d in days for a in d["attractions"]
        )
        total_hotels_fallback = sum(
            self._extract_first_number((d.get("hotel") or {}).get("estimated_cost"), 0)
            for d in days
        )
        total_meals_fallback = sum(
            self._extract_first_number(m.get("estimated_cost"), 0)
            for d in days for m in d["meals"]
        )
        total_transport_fallback = self._extract_first_number(raw.get("total_transportation"), 0)

        total_attractions = self._extract_first_number(raw.get("total_attractions"), total_attractions_fallback)
        total_hotels = self._extract_first_number(raw.get("total_hotels"), total_hotels_fallback)
        total_meals = self._extract_first_number(raw.get("total_meals"), total_meals_fallback)
        total_transportation = self._extract_first_number(raw.get("total_transportation"), total_transport_fallback)

        computed_total = total_attractions + total_hotels + total_meals + total_transportation
        total = self._extract_first_number(raw.get("total"), computed_total)
        if total <= 0:
            total = computed_total

        return {
            "total_attractions": total_attractions,
            "total_hotels": total_hotels,
            "total_meals": total_meals,
            "total_transportation": total_transportation,
            "total": total,
        }

    def _coerce_trip_plan_shape(
        self,
        data: Any,
        request: TripRequest,
        attraction_context: str = "",
        weather_context: str = "",
        hotel_context: str = "",
    ) -> Any:
        """将近似旅行计划结构强制归一化为 TripPlan 可接受的形状。"""
        if not isinstance(data, dict):
            return data

        normalized = self._normalize_planner_payload(data)
        if not isinstance(normalized, dict):
            return normalized

        # 已经满足标准结构时，直接返回。
        standard_keys = {"city", "start_date", "end_date", "days", "overall_suggestions"}
        if standard_keys.issubset(set(normalized.keys())):
            return normalized

        raw_days = normalized.get("days")
        if not isinstance(raw_days, list):
            raw_days = normalized.get("itinerary")
        if not isinstance(raw_days, list):
            raw_days = normalized.get("schedule")
        if not isinstance(raw_days, list):
            raw_days = []

        weather_info: List[dict] = []
        days: List[dict] = []

        for idx, raw_day in enumerate(raw_days):
            if not isinstance(raw_day, dict):
                continue

            day_index = self._extract_first_number(raw_day.get("day", raw_day.get("day_index")), idx + 1) - 1
            if day_index < 0:
                day_index = idx

            hotel = self._normalize_hotel_payload(
                raw_day.get("hotel")
                or raw_day.get("accommodation")
                or raw_day.get("lodging")
            )

            raw_attractions = (
                raw_day.get("attractions")
                or raw_day.get("spots")
                or raw_day.get("scenic_spots")
                or raw_day.get("itinerary")
                or []
            )
            attractions: List[dict] = []
            meals: List[dict] = []
            if isinstance(raw_attractions, list):
                for item in raw_attractions:
                    if isinstance(item, dict):
                        category_text = str(item.get("category") or item.get("type") or "").strip().lower()
                        meal_key_map = {
                            "早餐": "breakfast",
                            "早饭": "breakfast",
                            "breakfast": "breakfast",
                            "午餐": "lunch",
                            "中餐": "lunch",
                            "lunch": "lunch",
                            "晚餐": "dinner",
                            "晚饭": "dinner",
                            "dinner": "dinner",
                            "小吃": "snack",
                            "snack": "snack",
                        }
                        meal_type = meal_key_map.get(category_text)
                        if meal_type:
                            normalized_meal = self._normalize_meal_payload(item, meal_type)
                            if normalized_meal:
                                meals.append(normalized_meal)
                            continue
                    normalized_item = self._normalize_attraction_payload(item)
                    if normalized_item:
                        attractions.append(normalized_item)

            raw_meals = raw_day.get("meals") or raw_day.get("dining") or raw_day.get("food")
            if isinstance(raw_meals, dict):
                for meal_key in ("breakfast", "lunch", "dinner", "snack"):
                    if meal_key in raw_meals:
                        normalized_meal = self._normalize_meal_payload(raw_meals.get(meal_key), meal_key)
                        if normalized_meal:
                            meals.append(normalized_meal)
            elif isinstance(raw_meals, list):
                for meal in raw_meals:
                    normalized_meal = self._normalize_meal_payload(meal)
                    if normalized_meal:
                        meals.append(normalized_meal)

            for meal_key in ("breakfast", "lunch", "dinner", "snack"):
                if meal_key in raw_day:
                    normalized_meal = self._normalize_meal_payload(raw_day.get(meal_key), meal_key)
                    if normalized_meal:
                        meals.append(normalized_meal)

            # 去重：优先保留更具体的餐饮信息
            deduped_meals: List[dict] = []
            seen_meal_types = set()
            for meal in meals:
                meal_type = str(meal.get("type") or "")
                if meal_type in seen_meal_types:
                    continue
                seen_meal_types.add(meal_type)
                deduped_meals.append(meal)
            meals = deduped_meals

            existing_meal_types = {str(meal.get("type") or "") for meal in meals}
            for meal_key, fallback_name in (
                ("breakfast", "早餐推荐"),
                ("lunch", "午餐推荐"),
                ("dinner", "晚餐推荐"),
            ):
                if meal_key in existing_meal_types:
                    continue
                meals.append({
                    "type": meal_key,
                    "name": fallback_name,
                    "description": None,
                    "estimated_cost": {"breakfast": 25, "lunch": 55, "dinner": 75}[meal_key],
                })

            meal_order = {"breakfast": 0, "lunch": 1, "dinner": 2, "snack": 3}
            meals.sort(key=lambda meal: meal_order.get(str(meal.get("type") or ""), 99))

            description = str(
                raw_day.get("description")
                or raw_day.get("theme")
                or raw_day.get("summary")
                or f"第{day_index + 1}天行程"
            ).strip()

            transportation = str(
                raw_day.get("transportation")
                or raw_day.get("transport")
                or raw_day.get("traffic")
                or request.transportation
            ).strip()

            accommodation_value = raw_day.get("accommodation_type") or raw_day.get("accommodation")
            if isinstance(accommodation_value, dict):
                accommodation = str(accommodation_value.get("type") or accommodation_value.get("name") or request.accommodation).strip()
            else:
                accommodation = str(accommodation_value or request.accommodation).strip()

            day_payload = {
                "date": str(raw_day.get("date") or "").strip() or request.start_date,
                "day_index": day_index,
                "description": description,
                "transportation": transportation or request.transportation,
                "accommodation": accommodation or request.accommodation,
                "hotel": hotel,
                "attractions": attractions,
                "meals": meals,
            }
            days.append(day_payload)

            weather_text = raw_day.get("weather")
            if weather_text:
                weather_item = {"date": day_payload["date"], **self._normalize_weather_text(str(weather_text))}
                weather_info.append(weather_item)

        budget = self._normalize_budget_payload(normalized.get("budget"), days)

        # 若 planner 漏掉了某一天，按请求日期补齐空白日程，避免 4 天请求被渲染成 3 天。
        if len(days) < request.travel_days:
            existing_dates = {str(day.get("date") or "") for day in days}
            from datetime import datetime, timedelta
            start_dt = datetime.strptime(request.start_date, "%Y-%m-%d")

            for offset in range(request.travel_days):
                date_str = (start_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
                if date_str in existing_dates:
                    continue
                days.append({
                    "date": date_str,
                    "day_index": offset,
                    "description": f"第{offset + 1}天自由行与休整",
                    "transportation": request.transportation,
                    "accommodation": request.accommodation,
                    "hotel": None,
                    "attractions": [],
                    "meals": [
                        {"type": "breakfast", "name": "早餐推荐", "description": None, "estimated_cost": 25},
                        {"type": "lunch", "name": "午餐推荐", "description": None, "estimated_cost": 55},
                        {"type": "dinner", "name": "晚餐推荐", "description": None, "estimated_cost": 75},
                    ],
                })

            days.sort(key=lambda item: (str(item.get("date") or ""), int(item.get("day_index", 0))))
            for index, day in enumerate(days):
                day["day_index"] = index

        attraction_fallbacks = self._parse_attraction_context(attraction_context)
        hotel_fallback = self._parse_hotel_context(hotel_context)
        self._merge_attraction_fallbacks(days, attraction_fallbacks, request)
        self._repair_day_details(days, request, hotel_fallback)

        coerced = {
            "city": str(normalized.get("city") or request.city).strip() or request.city,
            "start_date": str(normalized.get("start_date") or request.start_date).strip() or request.start_date,
            "end_date": str(normalized.get("end_date") or request.end_date).strip() or request.end_date,
            "days": days,
            "weather_info": self._ensure_weather_info(
                normalized.get("weather_info") if isinstance(normalized.get("weather_info"), list) else weather_info,
                weather_context,
                request,
            ),
            "overall_suggestions": str(
                normalized.get("overall_suggestions")
                or normalized.get("summary")
                or normalized.get("title")
                or f"{request.city}{request.travel_days}日游行程建议"
            ).strip(),
            "budget": budget,
        }
        if request.travel_days and len(days) >= request.travel_days and f"{request.travel_days - 1}日" in coerced["overall_suggestions"]:
            coerced["overall_suggestions"] = coerced["overall_suggestions"].replace(f"{request.travel_days - 1}日", f"{request.travel_days}日")

        if self._needs_llm_detail_enrichment(coerced):
            enriched = self._enrich_missing_details_with_llm(
                coerced,
                request,
                attraction_context,
                weather_context,
                hotel_context,
            )
            if isinstance(enriched, dict):
                coerced = enriched

        return coerced

    def _parse_response(
        self,
        response: str,
        request: TripRequest,
        attraction_context: str = "",
        weather_context: str = "",
        hotel_context: str = "",
    ) -> TripPlan:
        """
        解析Agent响应，带有多层容错清理
        
        Args:
            response: Agent响应文本
            request: 原始请求
            
        Returns:
            旅行计划
        """
        import re as _re
        try:
            # 尝试从响应中提取JSON
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                # 如果没有找到闭合的 ```，说明输出被截断，取到末尾
                if json_end == -1 or json_end <= json_start:
                    json_str = response[json_start:].strip()
                else:
                    json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                if json_end == -1 or json_end <= json_start:
                    json_str = response[json_start:].strip()
                else:
                    json_str = response[json_start:json_end].strip()
            elif "{" in response:
                json_start = response.find("{")
                json_end = response.rfind("}")
                if json_end > json_start:
                    json_str = response[json_start:json_end + 1]
                else:
                    # 没有闭合的 }，取到末尾（截断场景）
                    json_str = response[json_start:]
            else:
                raise ValueError("响应中未找到JSON数据")
            
            # ====== 第1轮：基础清理 + 解析 ======
            json_str = self._sanitize_json_str(json_str)
            
            parse_attempts = [
                ("基础清理", json_str),
            ]

            # 预生成各轮修复候选
            fixed_quotes = self._fix_unescaped_quotes(json_str)
            parse_attempts.append(("修复未转义引号", fixed_quotes))

            # 截断修复
            repaired = self._repair_truncated_json(json_str)
            if repaired != json_str:
                parse_attempts.append(("截断修复", repaired))
                # 截断修复 + 引号修复
                repaired_fixed = self._fix_unescaped_quotes(repaired)
                if repaired_fixed != repaired:
                    parse_attempts.append(("截断+引号修复", repaired_fixed))

            # 暴力正则提取
            match = _re.search(r'\{[\s\S]*\}', json_str)
            if match:
                brutal = self._sanitize_json_str(match.group())
                brutal = self._fix_unescaped_quotes(brutal)
                parse_attempts.append(("正则提取", brutal))
                # 对正则提取的结果也做截断修复
                brutal_repaired = self._repair_truncated_json(brutal)
                if brutal_repaired != brutal:
                    parse_attempts.append(("正则+截断修复", brutal_repaired))

            # 依次尝试每种修复
            last_error = None
            for attempt_name, candidate in parse_attempts:
                try:
                    data = self._coerce_trip_plan_shape(
                        json.loads(candidate),
                        request,
                        attraction_context=attraction_context,
                        weather_context=weather_context,
                        hotel_context=hotel_context,
                    )
                    if attempt_name != "基础清理":
                        print(f"✅ JSON 通过「{attempt_name}」成功解析")
                    # 转换为TripPlan对象
                    return TripPlan(**data)
                except (json.JSONDecodeError, Exception) as e:
                    last_error = e
                    if attempt_name == "基础清理":
                        pos = e.pos if hasattr(e, 'pos') else 0
                        context_start = max(0, pos - 60)
                        context_end = min(len(candidate), pos + 60)
                        print(f"⚠️  首次 JSON 解析失败: {e}")
                        print(f"   出错位置附近内容: ...{candidate[context_start:context_end]}...")
                    else:
                        print(f"⚠️  「{attempt_name}」仍失败: {e}")

            # ====== 最终手段：LLM 修复 ======
            print("🔧 所有本地修复均失败，尝试使用 LLM 修复 JSON...")
            llm_fixed = self._llm_repair_json(json_str)
            llm_fixed = self._sanitize_json_str(llm_fixed)
            try:
                data = self._coerce_trip_plan_shape(
                    json.loads(llm_fixed),
                    request,
                    attraction_context=attraction_context,
                    weather_context=weather_context,
                    hotel_context=hotel_context,
                )
                print("✅ JSON 通过 LLM 修复成功解析")
                return TripPlan(**data)
            except Exception as e_llm:
                print(f"⚠️  LLM 修复后仍然解析失败: {e_llm}")
                # 最终 raise 最初的错误
                raise ValueError(f"行程 JSON 解析失败: {str(last_error)}") from last_error
            
        except ValueError:
            raise
        except Exception as e:
            print(f"⚠️  解析响应失败: {str(e)}")
            raise ValueError(f"行程 JSON 解析失败: {str(e)}") from e
    
    def _create_fallback_plan(self, request: TripRequest) -> TripPlan:
        """创建备用计划(当Agent失败时)"""
        from datetime import datetime, timedelta
        
        # 解析日期
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")
        
        # 创建每日行程
        days = []
        for i in range(request.travel_days):
            current_date = start_date + timedelta(days=i)
            
            day_plan = DayPlan(
                date=current_date.strftime("%Y-%m-%d"),
                day_index=i,
                description=f"第{i+1}天行程",
                transportation=request.transportation,
                accommodation=request.accommodation,
                attractions=[
                    Attraction(
                        name=f"{request.city}景点{j+1}",
                        address=f"{request.city}市",
                        location=Location(longitude=116.4 + i*0.01 + j*0.005, latitude=39.9 + i*0.01 + j*0.005),
                        visit_duration=120,
                        description=f"这是{request.city}的著名景点",
                        category="景点"
                    )
                    for j in range(2)
                ],
                meals=[
                    Meal(type="breakfast", name=f"第{i+1}天早餐", description="当地特色早餐"),
                    Meal(type="lunch", name=f"第{i+1}天午餐", description="午餐推荐"),
                    Meal(type="dinner", name=f"第{i+1}天晚餐", description="晚餐推荐")
                ]
            )
            days.append(day_plan)
        
        return TripPlan(
            city=request.city,
            start_date=request.start_date,
            end_date=request.end_date,
            days=days,
            weather_info=[],
            overall_suggestions=f"这是为您规划的{request.city}{request.travel_days}日游行程,建议提前查看各景点的开放时间。"
        )


# 全局多智能体系统实例
_multi_agent_planner = None


def get_trip_planner_agent() -> MultiAgentTripPlanner:
    """获取多智能体旅行规划系统实例(单例模式)"""
    global _multi_agent_planner

    if _multi_agent_planner is None:
        _multi_agent_planner = MultiAgentTripPlanner()

    return _multi_agent_planner


def reset_trip_planner_agent() -> None:
    """重置旅行规划多智能体实例（用于运行时配置更新后热生效）。"""
    global _multi_agent_planner
    _multi_agent_planner = None
