"""POI相关API路由"""

from urllib.parse import quote

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from typing import List, Optional
from fastapi.responses import Response
from ...services.amap_service import get_amap_service

router = APIRouter(prefix="/poi", tags=["POI"])


class POIDetailResponse(BaseModel):
    """POI详情响应"""
    success: bool
    message: str
    data: Optional[dict] = None


@router.get(
    "/detail/{poi_id}",
    response_model=POIDetailResponse,
    summary="获取POI详情",
    description="根据POI ID获取详细信息,包括图片"
)
async def get_poi_detail(poi_id: str):
    """
    获取POI详情
    
    Args:
        poi_id: POI ID
        
    Returns:
        POI详情响应
    """
    try:
        amap_service = get_amap_service()
        
        # 调用高德地图POI详情API
        result = amap_service.get_poi_detail(poi_id)
        
        return POIDetailResponse(
            success=True,
            message="获取POI详情成功",
            data=result
        )
        
    except Exception as e:
        print(f"❌ 获取POI详情失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"获取POI详情失败: {str(e)}"
        )


@router.get(
    "/search",
    summary="搜索POI",
    description="根据关键词搜索POI"
)
async def search_poi(keywords: str, city: str = "北京"):
    """
    搜索POI

    Args:
        keywords: 搜索关键词
        city: 城市名称

    Returns:
        搜索结果
    """
    try:
        amap_service = get_amap_service()
        result = amap_service.search_poi(keywords, city)

        return {
            "success": True,
            "message": "搜索成功",
            "data": result
        }

    except Exception as e:
        print(f"❌ 搜索POI失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"搜索POI失败: {str(e)}"
        )


@router.get(
    "/photo",
    summary="获取景点图片",
    description="根据景点名称从小红书获取图片"
)
async def get_attraction_photo(request: Request, name: str, city: Optional[str] = None):
    """
    获取景点图片

    Args:
        name: 景点名称
        city: 所在城市

    Returns:
        图片URL
    """
    try:
        from ...services.xhs_service import get_photo_from_xhs

        query_candidates = []
        scenic_type_tokens = ("公园", "景区", "古城", "寺", "祠", "园", "府", "山", "湖", "博物馆", "遗址")

        if city:
            query_candidates.extend([
                f"{city} {name} 景区 实拍",
                f"{city} {name} 旅游 风景",
                f"{city} {name} 打卡",
            ])

        query_candidates.extend([
            f"{name} 景区 实拍" if not any(token in name for token in scenic_type_tokens) else f"{name} 实拍",
            f"{name} 风景",
            f"{name} 旅游",
            name,
        ])

        photo_url = ""
        for query_kw in query_candidates:
            photo_url = await get_photo_from_xhs(query_kw)
            if photo_url:
                break

        if not photo_url:
            # 兜底：交由前端展示默认占位图
            print(f"⚠️ 无法为 {name} 找到对应的小红书景点图片，返回空")
            photo_url = ""
        else:
            # 不直接把小红书 CDN 外链暴露给前端，统一走后端代理，规避防盗链/CORS/导出失败。
            base = str(request.base_url).rstrip("/")
            proxied = f"{base}/api/poi/photo/proxy?src={quote(photo_url, safe='')}"
            photo_url = proxied
            
        return {
            "success": True,
            "message": "获取图片成功",
            "data": {
                "name": name,
                "photo_url": photo_url
            }
        }

    except Exception as e:
        print(f"❌ 获取景点图片失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"获取景点图片失败: {str(e)}"
        )


@router.get(
    "/photo/proxy",
    summary="图片代理",
    description="代理拉取景点图片，规避第三方图片防盗链与前端跨域加载失败"
)
async def proxy_attraction_photo(src: str = Query(..., description="原始图片 URL")):
    """代理第三方图片，让前端始终加载本域图片地址。"""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Referer": "https://www.xiaohongshu.com/",
        }
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            resp = await client.get(src, headers=headers)
            resp.raise_for_status()

        content_type = resp.headers.get("content-type", "image/jpeg")
        cache_control = resp.headers.get("cache-control", "public, max-age=86400")
        return Response(
            content=resp.content,
            media_type=content_type,
            headers={"Cache-Control": cache_control},
        )
    except Exception as e:
        print(f"❌ 图片代理失败: {src} -> {e}")
        raise HTTPException(status_code=502, detail=f"图片代理失败: {str(e)}")
