"""Synthetic explicit-range and exact-call context regressions. No model API."""
from typing import Any

import pytest
from pydantic import ValidationError

from harness import calcs
from harness.agent.literal_range import (
    canonical_literal,
    user_literal_range_error,
    user_literal_ranges,
)
from harness.analysis import analyze_hand
from harness.analysis.charts import parse_range
from harness.analysis.opponent_range import hero_cards, live_combos
from harness.analysis.tools.pot_odds import required_equity
from harness.calcs.routing import CalcRun, tools_for
from harness.contracts import ActionKind, EquityVsRangeParams, EquityVsRangeResult, Street
from harness.explanation.agent_checks import agent_context
from harness.explanation.question import agent_digest
from harness.memory.repos import AnalysesRepo, SessionsRepo
from tests.test_calcs import _player_with_session, stored_analysis
from tests.test_hand_replay import _postflop_hand
from tests.test_pokerdom_telegram import intake

__all__ = ["intake"]


@pytest.mark.parametrize('text',['Против диапазона SB QQ+, AK','диапазон qq+ ,  ak','диапазон QQ+,AKs,AKo'])
def test_literal_quote_normalization(text):
    assert user_literal_ranges([text])==frozenset([canonical_literal('QQ+,AK')])
    assert all(weight==1 for weight in parse_range(canonical_literal('QQ+, AK')).weights.values())
    assert user_literal_ranges(['покажи диапазон SB по чарту QQ+, AK'])==frozenset()
    assert user_literal_ranges(['какое эквити против Васи'])==frozenset()


def test_malformed_explicit_literal_is_not_silently_shortened_or_ignored():
    malformed='диапазон AA:2'
    assert user_literal_ranges([malformed])==frozenset()
    assert user_literal_range_error(malformed) is not None
    overlap='диапазон KJs+, KQs'
    assert user_literal_ranges([overlap])==frozenset()
    assert 'назван дважды' in (user_literal_range_error(overlap) or '')


@pytest.mark.parametrize('patch',[{'mode':'literal'}, {'mode':'chart','literal_source':'QQ+'},
 {'mode':'literal','literal_source':'QQ+','added':'AKs'},
 {'mode':'literal','literal_source':'QQ+','hands':''},
 {'mode':'literal','literal_source':'QQ+','analysis_id':0}])
def test_source_modes_reject_ambiguous_parameters(patch):
    data={'analysis_id':1,'opponent_position':'BB','street':Street.PREFLOP,'hands':'QQ+'}
    with pytest.raises(ValidationError):EquityVsRangeParams(**(data|patch))


@pytest.mark.parametrize('street',[Street.FLOP,Street.TURN,Street.RIVER])
def test_literal_contract_accepts_postflop_streets(street):
    params=EquityVsRangeParams(analysis_id=1,opponent_position='BB',street=street,
        hands='QQ+',mode='literal',literal_source='QQ+')
    assert params.street is street


async def test_literal_uses_all_weights_no_chart_and_exact_dead_cards(db,monkeypatch):
    player,sid=await _player_with_session(db,tg_user_id=45001)
    aid=await stored_analysis(db,session_id=sid)
    hand=await AnalysesRepo(db).enriched_hand(aid,player);assert hand is not None
    def no_chart(*args,**kwargs):raise AssertionError('literal must not select a chart')
    monkeypatch.setattr(calcs,'equity_spot',no_chart)
    seen=[]
    original=calcs.equity_vs_range
    def count(hero,rng,board,**kwargs):
        seen.append(rng)
        return original(hero,rng,board,**kwargs)
    monkeypatch.setattr(calcs,'equity_vs_range',count)
    notation=canonical_literal('QQ+,AK')
    result=await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position='BB',
        street=Street.PREFLOP,hands=notation,mode='literal',literal_source=notation))
    assert seen and set(seen[0].weights.values())=={1.0}
    assert result.range_source=='user_literal'
    assert result.live_combos==live_combos(parse_range(notation),hero_cards(hand.hand))
    assert result.preflop_equity is not None and result.literal_equity is None
    old_serialized=result.model_dump(mode='json')
    old_serialized.pop('literal_equity')
    assert EquityVsRangeResult.model_validate(old_serialized).literal_equity is None
    digest=agent_digest(result)
    assert 'Явный диапазон пользователя (допущение)' in digest.text
    assert 'Веса взяты из записи пользователя' in digest.text
    assert 'Диапазон, суженный агентом' not in digest.text
    assert 'сужение диапазона агентом' not in digest.text
    with pytest.raises(ValueError):await calcs.run(db,player+1,EquityVsRangeParams(
        analysis_id=aid,opponent_position='BB',street=Street.PREFLOP,hands=notation,mode='literal',literal_source=notation))


@pytest.mark.parametrize('street, expected_board',[
    (Street.PREFLOP, []),
    (Street.FLOP, ['Qc','7d','2s']),
    (Street.TURN, ['Qc','7d','2s','9h']),
    (Street.RIVER, ['Qc','7d','2s','9h','3c']),
])
async def test_literal_passes_only_the_requested_streets_board(db,monkeypatch,street,expected_board):
    player,sid=await _player_with_session(db,tg_user_id=45100+list(Street).index(street))
    aid=await stored_analysis(db,session_id=sid)
    enriched=await AnalysesRepo(db).enriched_hand(aid,player)
    assert enriched is not None
    hand=enriched.hand.model_copy(update={'boards':{
        Street.FLOP:['Qc','7d','2s'],Street.TURN:['9h'],Street.RIVER:['3c']}})
    async def selected_hand(*_args):return hand
    monkeypatch.setattr(calcs,'_analysed_hand',selected_hand)
    seen=[]
    def fake_equity(hero,rng,board,**_kwargs):
        seen.append((tuple(hero),list(board),rng))
        return .375
    monkeypatch.setattr(calcs,'equity_vs_range',fake_equity)
    result=await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position='BB',
        street=street,hands='QQ+',mode='literal',literal_source='QQ+'))
    assert seen and seen[0][:2]==(('Kd','Tc'),expected_board)
    assert result.live_combos==live_combos(parse_range('QQ+'),['Kd','Tc',*expected_board])
    if street is Street.PREFLOP:
        assert result.preflop_equity==.375 and result.literal_equity is None
    else:
        assert result.preflop_equity is None and result.literal_equity==.375


async def test_literal_rejects_invalid_visible_cards_before_simulation(db,monkeypatch):
    player,sid=await _player_with_session(db,tg_user_id=45110)
    aid=await stored_analysis(db,session_id=sid)
    enriched=await AnalysesRepo(db).enriched_hand(aid,player)
    assert enriched is not None
    base=enriched.hand.model_copy(update={'boards':{
        Street.FLOP:['Qc','7d','2s'],Street.TURN:['9h'],Street.RIVER:['3c']}})
    cases=[
        (base.model_copy(update={'dealt':{'Hero':[]}}),Street.FLOP,'две известные'),
        (base.model_copy(update={'boards':{Street.FLOP:['Qc','7d']}}),Street.FLOP,'должно быть 3 карт'),
        (base.model_copy(update={'boards':{Street.FLOP:['Qc','7d','2s']}}),Street.TURN,'на тёрне'),
        (base.model_copy(update={'boards':{Street.FLOP:['Kd','7d','2s']}}),Street.FLOP,'пересекаются'),
    ]
    calls=[]
    def fail_if_simulated(*_args,**_kwargs):
        calls.append(True)
        raise AssertionError('invalid visible cards reached the simulator')
    monkeypatch.setattr(calcs,'equity_vs_range',fail_if_simulated)
    for hand,street,message in cases:
        async def selected_hand(*_args,hand=hand):return hand
        monkeypatch.setattr(calcs,'_analysed_hand',selected_hand)
        with pytest.raises(ValueError,match=message):
            await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position='BB',
                street=street,hands='QQ+',mode='literal',literal_source='QQ+'))
    assert calls==[]


@pytest.mark.parametrize('position',['UTG+2','BTN'])
async def test_literal_rejects_a_missing_or_hero_opponent_position(db,monkeypatch,position):
    player,sid=await _player_with_session(db,tg_user_id=45114+int(position=='BTN'))
    aid=await stored_analysis(db,session_id=sid)
    calls=[]
    def fail_if_simulated(*_args,**_kwargs):
        calls.append(True)
        raise AssertionError('invalid opponent position reached the simulator')
    monkeypatch.setattr(calcs,'equity_vs_range',fail_if_simulated)
    with pytest.raises(ValueError,match='opponent position absent or belongs to hero'):
        await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position=position,
            street=Street.PREFLOP,hands='QQ+',mode='literal',literal_source='QQ+'))
    assert calls==[]


async def test_literal_refuses_a_range_blocked_by_hero_and_board(db,monkeypatch):
    player,sid=await _player_with_session(db,tg_user_id=45111)
    aid=await stored_analysis(db,session_id=sid)
    enriched=await AnalysesRepo(db).enriched_hand(aid,player)
    assert enriched is not None
    hand=enriched.hand.model_copy(update={
        'dealt':{'Hero':['As','Kd']},
        'boards':{Street.FLOP:['Ah','Ad','2c'],Street.TURN:['Ac'],Street.RIVER:['3d']},
    })
    async def selected_hand(*_args):return hand
    monkeypatch.setattr(calcs,'_analysed_hand',selected_hand)
    def fail_if_simulated(*_args,**_kwargs):raise AssertionError('blocked range reached the simulator')
    monkeypatch.setattr(calcs,'equity_vs_range',fail_if_simulated)
    with pytest.raises(ValueError,match='no live combinations'):
        await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position='BB',
            street=Street.RIVER,hands='AA',mode='literal',literal_source='AA'))


async def test_literal_weighted_river_anchor_and_shared_royal_flush(db,monkeypatch):
    player,sid=await _player_with_session(db,tg_user_id=45112)
    aid=await stored_analysis(db,session_id=sid)
    enriched=await AnalysesRepo(db).enriched_hand(aid,player)
    assert enriched is not None
    hands=[
        (['Ts','Td'],{Street.FLOP:['2d','Jd','Ah'],Street.TURN:['5d'],Street.RIVER:['3c']},
         'AA, 99:0.5',6.0,.5),
        (['2c','3c'],{Street.FLOP:['As','Ks','Qs'],Street.TURN:['Js'],Street.RIVER:['Ts']},
         '44',6.0,.5),
    ]
    for hero,boards,notation,combos,equity in hands:
        hand=enriched.hand.model_copy(update={'dealt':{'Hero':hero},'boards':boards})
        async def selected_hand(*_args,hand=hand):return hand
        monkeypatch.setattr(calcs,'_analysed_hand',selected_hand)
        result=await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position='BB',
            street=Street.RIVER,hands=notation,mode='literal',literal_source=notation))
        assert result.live_combos==combos
        assert result.literal_equity==pytest.approx(equity,abs=.01)


async def test_literal_turn_cache_ignores_future_and_showdown_cards_but_keys_board_and_weights(
    db,monkeypatch
):
    from harness.analysis.charts import to_notation

    player,sid=await _player_with_session(db,tg_user_id=45113)
    aid=await stored_analysis(db,session_id=sid)
    enriched=await AnalysesRepo(db).enriched_hand(aid,player)
    assert enriched is not None
    base=enriched.hand.model_copy(update={'boards':{
        Street.FLOP:['Qc','7d','2s'],Street.TURN:['9h'],Street.RIVER:['3c']}})
    selected=base
    async def selected_hand(*_args):return selected
    monkeypatch.setattr(calcs,'_analysed_hand',selected_hand)
    seen=[]
    def count(hero,rng,board,**_kwargs):
        seen.append((tuple(hero),list(board),to_notation(rng)))
        return .42
    monkeypatch.setattr(calcs,'equity_vs_range',count)

    async def calculate(notation='QQ+, AKs, AKo'):
        return await calcs.run(db,player,EquityVsRangeParams(analysis_id=aid,opponent_position='BB',
            street=Street.TURN,hands=notation,mode='literal',literal_source=notation))

    await calculate()
    changed_future=base.model_copy(update={
        'boards':{Street.FLOP:['Qc','7d','2s'],Street.TURN:['9h'],Street.RIVER:['4s']},
        'dealt':{'Hero':['Kd','Tc'],'P2':['As','Ah']},
    })
    selected=changed_future
    await calculate()
    await calculate()
    assert len(seen)==1
    assert seen[0][:2]==(('Kd','Tc'),['Qc','7d','2s','9h'])

    selected=base.model_copy(update={'boards':{
        Street.FLOP:['Qc','7d','2s'],Street.TURN:['8h'],Street.RIVER:['3c']}})
    await calculate()
    assert len(seen)==2
    await calculate('QQ+, AKs:0.5, AKo')
    assert len(seen)==3


async def test_tool_literal_current_owner_quote_guard_and_no_chart_fallback(db):
    player,sid=await _player_with_session(db,tg_user_id=45002)
    aid=await stored_analysis(db,session_id=sid)
    revision=await SessionsRepo(db).select_context(sid,player)
    await SessionsRepo(db).publish_analysis(sid,player,revision,aid)
    state=CalcRun(max_calcs=8,sizes_from=frozenset(),analysis_id=aid)
    state.user_literal_ranges=user_literal_ranges(['диапазон QQ+, AK'])
    state.literal_required=True
    tool: Any=next(t.function for t in tools_for(db,player,sid,state) if t.name=='equity_vs_range')
    assert 'mode=literal' in await tool(opponent_position='BB',street=Street.PREFLOP,hands='QQ+,AK')
    assert 'явно написанная' in await tool(opponent_position='BB',street=Street.PREFLOP,hands='22',mode='literal')
    flop=await tool(opponent_position='BB',street=Street.FLOP,hands='QQ+,AK',mode='literal')
    assert not isinstance(flop,str)
    assert state.results[-1].literal_equity is not None
    output=await tool(opponent_position='BB',street=Street.PREFLOP,hands='qq+, ak',mode='literal')
    assert not isinstance(output,str)
    assert state.narrowings==[]
    await SessionsRepo(db).select_context(sid,player)
    assert 'Текущая рука изменилась' in await tool(opponent_position='BB',street=Street.PREFLOP,hands='QQ+,AK',mode='literal')


async def test_tool_malformed_literal_requires_correction_without_using_a_previous_range(db):
    player,sid=await _player_with_session(db,tg_user_id=45003)
    aid=await stored_analysis(db,session_id=sid)
    revision=await SessionsRepo(db).select_context(sid,player)
    await SessionsRepo(db).publish_analysis(sid,player,revision,aid)
    state=CalcRun(max_calcs=8,sizes_from=frozenset(),analysis_id=aid)
    state.user_literal_ranges=user_literal_ranges(['диапазон QQ+'])
    state.literal_error=user_literal_range_error('диапазон AA:2')
    state.literal_required=True
    tool: Any=next(t.function for t in tools_for(db,player,sid,state) if t.name=='equity_vs_range')
    response=await tool(opponent_position='BB',street=Street.PREFLOP,hands='QQ+',mode='literal')
    assert 'некорректный вес' in response
    assert 'не подставлен' in response
    assert state.results==[]
    assert state.narrowings==[]


async def test_synthetic_gg_hand_history_runs_literal_turn_through_the_agent(db_factory):
    from textwrap import dedent

    from pydantic_ai.models.function import FunctionModel

    from harness.agent.history import (
        dump_history,
        literal_equity_numbers_in,
        load_history,
        narrowings_in,
    )
    from harness.agent.run import run_agent_turn
    from harness.analysis import analyze_hand
    from harness.calcs.routing import CalcRun, tools_for
    from harness.contracts import EquityVsRangeParams
    from harness.engine import enrich
    from harness.memory.repos import HandsRepo, PlayersRepo
    from harness.normalizer import normalize
    from harness.parsers.hh_parser import parse_hand
    from harness.platform.llm import LLM
    from harness.presentation.messages import agent_turn_msg
    from tests.test_agent import _TurnScript
    from tests.test_question_routing import _TEST_CFG, _scope

    hh=dedent("""\
        Poker Hand #SYNTH-LITERAL-1: Tournament #900001, Synthetic $0 Hold'em No Limit - Level1(50/100(0)) - 2026/11/28 12:00:00
        Table 'synthetic' 6-max Seat #4 is the button
        Seat 1: P1 (5,000 in chips)
        Seat 2: P2 (5,000 in chips)
        Seat 3: P3 (5,000 in chips)
        Seat 4: Hero (5,000 in chips)
        Seat 5: P5 (5,000 in chips)
        Seat 6: P6 (5,000 in chips)
        P5: posts small blind 50
        P6: posts big blind 100
        *** HOLE CARDS ***
        Dealt to P1
        Dealt to P2
        Dealt to P3
        Dealt to Hero [Kd Tc]
        Dealt to P5
        Dealt to P6
        P1: folds
        P2: folds
        P3: folds
        Hero: raises 200 to 250
        P5: folds
        P6: calls 150
        *** FLOP *** [Qc 7d 2s]
        P6: checks
        Hero: bets 160
        P6: calls 160
        *** TURN *** [Qc 7d 2s] [9h]
        P6: checks
        Hero: checks
        *** RIVER *** [Qc 7d 2s 9h] [3c]
        P6: checks
        Hero: checks
        P6: shows [As Ah]
        Hero: shows [Kd Tc]
        P6 collected 870 from pot
        *** SUMMARY ***
        Total pot 870 | Rake 0 | Jackpot 0 | Bingo 0 | Fortune 0 | Tax 0
        Board [Qc 7d 2s 9h 3c]
        Seat 1: P1 folded before Flop
        Seat 2: P2 folded before Flop
        Seat 3: P3 folded before Flop
        Seat 4: Hero (button) showed [Kd Tc] and lost
        Seat 5: P5 (small blind) folded before Flop
        Seat 6: P6 (big blind) showed [As Ah] and won (870)
        """)

    async with db_factory() as db:
        player_id,session_id,trace_id=await _scope(db,45120)
        raw=parse_hand(hh,source_ref='synthetic-literal.txt')
        assert raw.unknown_lines==[]
        enriched=enrich(normalize(raw))
        assert enriched.hand.boards[Street.TURN]==['9h']
        hand_id=await HandsRepo(db).save_raw(session_id=session_id,raw=raw)
        await HandsRepo(db).save_canonical(hand_id,enriched.hand)
        await HandsRepo(db).save_enriched(hand_id,enriched)
        analysis_id=await AnalysesRepo(db).save(hand_id=hand_id,result=analyze_hand(enriched),
            decision_points=enriched.report.decision_points)
        revision=await SessionsRepo(db).select_context(session_id,player_id)
        assert await SessionsRepo(db).publish_analysis(session_id,player_id,revision,analysis_id)
        await db.commit()
        context=agent_context(analyze_hand(enriched),enriched)
        question='Какое эквити на тёрне против диапазона BB AA, 99:0.5?'
        script=_TurnScript([
            ([('equity_vs_range',{'opponent_position':'BB','street':'turn',
                'hands':'AA, 99:0.5','mode':'literal'})], 'Готово.'),
        ])
        llm=LLM(_TEST_CFG,db_factory,model_override=FunctionModel(script))
        turn=await run_agent_turn(db,llm,player_id=player_id,session_id=session_id,
            trace_id=trace_id,text=question,history=[],context=context,analysis_id=analysis_id,
            system_prompt='Синтетический системный промпт')
        assert turn.state=='numbers'
        result=turn.results[0]
        assert isinstance(result,EquityVsRangeResult)
        assert result.street is Street.TURN and result.range_source=='user_literal'
        assert result.live_combos==7.5 and result.literal_equity is not None
        assert turn.calls[0]['zone']=='assuming'
        assert turn.calls[0]['params']['mode']=='literal'
        assert narrowings_in(turn.messages)==[]
        restored=load_history(dump_history(turn.saved_messages(None)))
        assert literal_equity_numbers_in(restored)=={round(100*result.literal_equity,1)}
        visible=agent_turn_msg(turn.state,turn.prose,turn.results,from_context=turn.from_context,
            job_id=1).text
        assert 'Тёрн' in visible and 'BB' in visible and 'AA' in visible and '99:0.5' in visible
        assert '(допущение)' in visible

        stranger=await PlayersRepo(db).get_or_create(tg_user_id=45121)
        with pytest.raises(ValueError,match='разбора этой руки нет'):
            await calcs.run(db,stranger.id,EquityVsRangeParams(analysis_id=analysis_id,
                opponent_position='BB',street=Street.TURN,hands='AA, 99:0.5',mode='literal',
                literal_source='AA, 99:0.5'))

        replacement_raw=parse_hand(hh.replace('SYNTH-LITERAL-1','SYNTH-LITERAL-2'),
            source_ref='synthetic-literal-2.txt')
        replacement=enrich(normalize(replacement_raw))
        replacement_hand_id=await HandsRepo(db).save_raw(session_id=session_id,raw=replacement_raw)
        await HandsRepo(db).save_canonical(replacement_hand_id,replacement.hand)
        await HandsRepo(db).save_enriched(replacement_hand_id,replacement)
        replacement_id=await AnalysesRepo(db).save(hand_id=replacement_hand_id,
            result=analyze_hand(replacement),decision_points=replacement.report.decision_points)
        revision=await SessionsRepo(db).select_context(session_id,player_id)
        assert await SessionsRepo(db).publish_analysis(session_id,player_id,revision,replacement_id)
        stale=CalcRun(max_calcs=8,sizes_from=frozenset(),analysis_id=analysis_id)
        stale.user_literal_ranges=user_literal_ranges([question])
        stale.literal_required=True
        stale.discussion_session_id=session_id
        equity_tool=next(tool.function for tool in tools_for(db,player_id,session_id,stale)
            if tool.name=='equity_vs_range')
        refusal=await equity_tool(opponent_position='BB',street=Street.TURN,
            hands='AA, 99:0.5',mode='literal')
        assert 'Текущая рука изменилась' in refusal


def test_exact_call_context_labels_pre_action_bank_and_registers_numbers():
    en=_postflop_hand()
    analysis=analyze_hand(en)
    # Independent unequal money values make pre-bet vs pre-call visible.
    point=en.report.decision_points[0].model_copy(deep=True)
    point.to_call=317;point.pot_before=1729
    point.action.kind=ActionKind.CALL
    en.report.decision_points=[point]
    context=agent_context(analysis,en)
    line=next(line for line in context.text.splitlines() if line.startswith('Точный колл'))
    assert 'банк перед действием героя (ставка соперника уже включена) 1729 фишек' in line
    assert 'доплата героя 317 фишек' in line and 'банк после колла 2046 фишек' in line
    assert '1412 фишек' not in line  # pre-bet bank must not be labelled pre-call
    assert {1729,317,2046,round(100*required_equity(317,1729),8)} <= context.allowed


async def test_persisted_vision_two_followups_use_exact_context_and_literal_tool(intake,monkeypatch):
    from pydantic_ai.models.function import FunctionModel
    from sqlalchemy import text

    from harness.agent.history import dump_history, load_history
    from harness.agent.run import run_agent_turn
    from harness.contracts.pokerdom_vision import PokerdomEvent
    from harness.platform.llm import LLM
    from harness.worker.pipeline import _agent_context, run_job
    from tests.test_agent import _TurnScript
    from tests.test_pokerdom_nickname import v2
    from tests.test_pokerdom_telegram import observed, start
    from tests.test_pokerdom_vision import showdown_table
    from tests.test_question_routing import _TEST_CFG
    from tests.test_vision_autosave import worker
    source=showdown_table(explicit=False)
    source.events=source.events[:-2]
    source.events += [PokerdomEvent(number=len(source.events)+i+1,player=actor,
        street=Street.RIVER,token=token,amount=amount,amount_text=str(amount) if amount else None)
        for i,(actor,token,amount) in enumerate([('B','B',200),('A','C',200)])]
    source.pot_after_street[Street.RIVER]=820
    reading=v2(source);reading.format_observation=observed().format_observation
    async def saved_ocr(*args,**kwargs):return reading,None
    monkeypatch.setattr('harness.worker.pokerdom.read_pokerdom',saved_ocr)
    job=await start(intake);await run_job(job,worker(intake))
    async with intake.db_factory() as db:
        state=await SessionsRepo(db).agent_state(job.session_id)
        assert state.last_analysis_id is not None
        context=await _agent_context(db,state.last_analysis_id,job.player_id,job.session_id)
        assert context is not None and 'Точный колл, ривер' in context.text
        trace_id=await db.scalar(text('select id from traces limit 1'))
        await db.commit()
        # Model double chooses the production tool by its real schema; no API.
        script=_TurnScript([
            ([], 'Точный банк перед вашим действием уже включает ставку соперника.'),
            ([('equity_vs_range',{'opponent_position':'BB','street':'river','hands':'QQ+, AK','mode':'literal'})],
             'Расчёт для диапазона пользователя готов (допущение).'),
            ([('equity_vs_range',{'opponent_position':'BB','street':'preflop','hands':'QQ+, AK','mode':'literal'})],
             'Эквити против этого диапазона рассчитано.'),
        ])
        llm=LLM(_TEST_CFG,intake.db_factory,model_override=FunctionModel(script))
        first=await run_agent_turn(db,llm,player_id=job.player_id,session_id=job.session_id,
            trace_id=trace_id,text='Шансы банка перед моим коллом на ривере?',history=[],context=context,
            analysis_id=state.last_analysis_id,system_prompt='Синтетический системный промпт')
        assert first.state=='prose' and first.from_context
        second=await run_agent_turn(db,llm,player_id=job.player_id,session_id=job.session_id,
            trace_id=trace_id,text='Какое эквити на ривере против диапазона BB QQ+, AK?',
            history=load_history(dump_history(first.saved_messages(None))),context=context,
            analysis_id=state.last_analysis_id,system_prompt='Синтетический системный промпт')
        assert second.state=='numbers' and second.prose is None
        assert isinstance(second.results[0],EquityVsRangeResult)
        assert second.results[0].range_source=='user_literal'
        assert second.results[0].street is Street.RIVER
        assert second.results[0].literal_equity is not None
        assert second.results[0].preflop_equity is None
        assert second.calls[0]['params']['analysis_id']==state.last_analysis_id
        assert second.calls[0]['params']['mode']=='literal'
        assert second.calls[0]['zone']=='assuming'
        assert 'QQ' in second.results[0].range_text
        assert await db.scalar(text('select count(*) from hands'))==1
        assert await db.scalar(text('select count(*) from analyses'))==1
        from harness.agent.history import literal_equity_numbers_in, narrowings_in
        from harness.presentation.messages import agent_turn_msg
        equity_pct=round(100*second.results[0].literal_equity,1)
        assert literal_equity_numbers_in(load_history(dump_history(second.saved_messages(None))))=={equity_pct}
        assert narrowings_in(second.messages)==[]
        shown=agent_turn_msg(second.state,second.prose,second.results,from_context=second.from_context,
            job_id=job.id)
        assert 'Ривер' in shown.text and 'BB' in shown.text and 'заданного вами диапазона' in shown.text
        assert f'{equity_pct:g}%' in shown.text and '(допущение)' in shown.text
        repeat_script=_TurnScript([
            ([('equity_vs_range',{'opponent_position':'BB','street':'preflop',
                'hands':'QQ+, AK','mode':'literal'})], 'Эквити против этого диапазона рассчитано.'),
        ])
        repeat_llm=LLM(_TEST_CFG,intake.db_factory,model_override=FunctionModel(repeat_script))
        third=await run_agent_turn(db,repeat_llm,player_id=job.player_id,session_id=job.session_id,
            trace_id=trace_id,text='А до флопа против того же диапазона BB?',
            history=load_history(dump_history(second.saved_messages(None))),context=context,
            analysis_id=state.last_analysis_id,system_prompt='Синтетический системный промпт')
        assert third.state=='numbers'
        assert third.results[0].range_source=='user_literal'
        assert third.results[0].preflop_equity is not None
        assert third.results[0].literal_equity is None
        assert await db.scalar(text('select count(*) from hands'))==1
        assert await db.scalar(text('select count(*) from analyses'))==1
