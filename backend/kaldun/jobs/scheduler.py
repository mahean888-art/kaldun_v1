"""APScheduler daemon for the continuous loop: nightly 06:00 UTC, weekly Sunday 07:00 UTC."""

from __future__ import annotations

import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from kaldun.config import get_settings
from kaldun.jobs.nightly import run_nightly
from kaldun.jobs.weekly import run_weekly

log = logging.getLogger("kaldun.scheduler")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    sched = BlockingScheduler(timezone="UTC")
    sched.add_job(lambda: run_nightly(get_settings()), CronTrigger(hour=6, minute=0), id="nightly")
    sched.add_job(lambda: run_weekly(get_settings()), CronTrigger(day_of_week="sun", hour=7, minute=0),
                  id="weekly")
    log.info("scheduler up: nightly 06:00 UTC, weekly Sun 07:00 UTC")
    sched.start()
