from pprint import pprint
from paddlenlp import Taskflow

schema = ["时间", "出发地", "目的地", "费用"]
ie = Taskflow("information_extraction", schema=schema, model="uie-base")

text = "10月16日高铁从杭州到上海南站车次D5414共48元"
pprint(ie(text))

schema_football=["场地","时间","人数","比分"]
ie = Taskflow("information_extraction", schema=schema_football, model="uie-base")
text_football="2026-03-31下午，在北京工人体育场举行了中超联赛第5轮的一场比赛，上座人数有5万人，最终双方占成了0:0"
pprint(ie(text_football))